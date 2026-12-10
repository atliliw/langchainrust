// crates/lc-prompts/src/chat_prompt_template.rs
//! Chat message template

use crate::error::PromptsError;
use crate::template_parser::{
    format_template_vars, parse_template, template_variables, validate_template, LayeredVars,
    TemplateSegment, TemplateVars,
};
use crate::validation::{dedup_in_order, diff_variables, VariableDiff};
use async_trait::async_trait;
use lc_core::runnables::{LcelError, Runnable, RunnableConfig};
use lc_schema::{ContentPart, Message, MessageType};
use std::collections::HashMap;

/// Role name used in error messages and `Display`, so the two cannot drift.
fn role_name(message_type: &MessageType) -> &'static str {
    match message_type {
        MessageType::System => "System",
        MessageType::Human => "Human",
        MessageType::AI => "AI",
        MessageType::Tool { .. } => "Tool",
    }
}

/// A single entry in a [`ChatPromptTemplate`]: either a concrete message (whose
/// content may contain `{variable}` markers) or a message **placeholder** that
/// inserts a `Vec<Message>` supplied at render time.
///
/// Use [`MessageTemplate::placeholder`] (directly, through
/// [`ChatPromptTemplate::from_templates`]) or the convenience
/// [`ChatPromptTemplate::with_placeholder`] builder.
#[derive(Debug, Clone)]
pub struct MessageTemplate {
    message: Message,
    placeholder: Option<String>,
}

impl MessageTemplate {
    /// Wraps a concrete message. Its content is parsed as a `{variable}`
    /// template like any other chat-template message.
    pub fn new(message: Message) -> Self {
        Self {
            message,
            placeholder: None,
        }
    }

    /// Creates a whole-message slot named `name`.
    ///
    /// At render time the slot is replaced by the `Vec<Message>` registered
    /// under `name` in [`ChatPromptInput::messages`]. Renders driven by the
    /// plain variable maps treat the slot as empty (no message is emitted).
    pub fn placeholder(name: impl Into<String>) -> Self {
        Self {
            message: Message::human(""),
            placeholder: Some(name.into()),
        }
    }

    /// The underlying message (a placeholder carries an empty `Human` message).
    pub fn message(&self) -> &Message {
        &self.message
    }

    /// The placeholder name, or `None` for a concrete message.
    pub fn placeholder_name(&self) -> Option<&str> {
        self.placeholder.as_deref()
    }
}

/// Render input that carries both string variables and message lists.
///
/// This is the input type for [`ChatPromptTemplate::format_with_messages`]. It
/// exists alongside the plain `HashMap<String, String>` / `HashMap<String,
/// Value>` render paths so those keep working unchanged: those paths simply
/// render placeholders as empty, while this one fills them.
#[derive(Debug, Clone, Default)]
pub struct ChatPromptInput {
    /// String variables substituted into message contents.
    pub variables: HashMap<String, String>,
    /// Message lists keyed by placeholder name.
    pub messages: HashMap<String, Vec<Message>>,
}

impl ChatPromptInput {
    /// Creates an empty input (no variables, no messages).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a string variable.
    pub fn with_var(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.variables.insert(name.into(), value.into());
        self
    }

    /// Registers the messages that fill the placeholder named `name`.
    pub fn with_messages(
        mut self,
        name: impl Into<String>,
        messages: impl Into<Vec<Message>>,
    ) -> Self {
        self.messages.insert(name.into(), messages.into());
        self
    }
}

/// Chat prompt template
///
/// Supports a multi-message template; each message's content can use `{variable}` format.
/// Message content is parsed once at construction; `format` replaces placeholders directly
/// instead of re-scanning the regex every time.
///
/// A template may also contain message placeholders (see [`MessageTemplate`]),
/// filled only by [`format_with_messages`](Self::format_with_messages).
#[derive(Debug)]
pub struct ChatPromptTemplate {
    messages: Vec<Message>,
    segments: Vec<Vec<TemplateSegment>>,
    /// Parallel to each message's `content_parts`: one segment list per part
    /// (empty for non-text parts). Text parts are rendered in place so ordered
    /// content parts receive the same variable substitution as `content`.
    part_segments: Vec<Vec<Vec<TemplateSegment>>>,
    /// Parallel to `messages`: `Some(name)` marks a message placeholder.
    placeholders: Vec<Option<String>>,
    /// Variables pre-filled by [`partial`](Self::partial).
    defaults: HashMap<String, String>,
}

impl ChatPromptTemplate {
    /// Creates a new chat template
    ///
    /// # Arguments
    /// * `messages` - Message list; message content can use `{variable}` markers
    ///
    /// # Example
    /// ```ignore
    /// let template = ChatPromptTemplate::new(vec![
    ///     Message::system("You are a {role} assistant."),
    ///     Message::human("Hello, I am {name}."),
    /// ]);
    /// let mut vars = HashMap::new();
    /// vars.insert("role", "programming");
    /// vars.insert("name", "Alice");
    /// let messages = template.format(&vars).unwrap();
    /// ```
    pub fn new(messages: Vec<Message>) -> Self {
        Self::from_templates(
            messages
                .into_iter()
                .map(MessageTemplate::new)
                .collect::<Vec<_>>(),
        )
    }

    /// Builds a template from [`MessageTemplate`]s, which may mix concrete
    /// messages and placeholders.
    pub fn from_templates(templates: impl Into<Vec<MessageTemplate>>) -> Self {
        let templates = templates.into();
        let segments = templates
            .iter()
            .map(|template| parse_template(&template.message.content))
            .collect();
        let part_segments = templates
            .iter()
            .map(|template| {
                template
                    .message
                    .content_parts
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text { text } => parse_template(text),
                        _ => Vec::new(),
                    })
                    .collect()
            })
            .collect();
        let placeholders = templates
            .iter()
            .map(|template| template.placeholder.clone())
            .collect();
        let messages = templates
            .into_iter()
            .map(|template| template.message)
            .collect();
        Self {
            messages,
            segments,
            part_segments,
            placeholders,
            defaults: HashMap::new(),
        }
    }

    /// Appends a message placeholder named `name` and returns the template.
    ///
    /// ```ignore
    /// let template = ChatPromptTemplate::from_messages([Message::system("...")])
    ///     .with_placeholder("history");
    /// ```
    pub fn with_placeholder(mut self, name: impl Into<String>) -> Self {
        let placeholder = MessageTemplate::placeholder(name);
        self.messages.push(placeholder.message.clone());
        self.segments.push(Vec::new());
        self.part_segments.push(Vec::new());
        self.placeholders.push(placeholder.placeholder);
        self
    }

    /// Returns a copy of this template with `variables` pre-filled.
    ///
    /// The receiver is left unchanged. Values passed explicitly to
    /// [`format`](Self::format) / [`format_with_messages`](Self::format_with_messages)
    /// still win over pre-filled ones.
    pub fn partial(&self, variables: HashMap<String, String>) -> ChatPromptTemplate {
        let mut defaults = self.defaults.clone();
        defaults.extend(variables);
        ChatPromptTemplate {
            messages: self.messages.clone(),
            segments: self.segments.clone(),
            part_segments: self.part_segments.clone(),
            placeholders: self.placeholders.clone(),
            defaults,
        }
    }

    /// The variables pre-filled by [`partial`](Self::partial).
    pub fn partial_variables(&self) -> &HashMap<String, String> {
        &self.defaults
    }

    /// Names of the message placeholders in this template, in order.
    pub fn placeholder_names(&self) -> Vec<String> {
        self.placeholders.iter().flatten().cloned().collect()
    }

    /// Formats the template, replacing variables in all messages
    ///
    /// # Arguments
    /// * `variables` - Variable mapping
    ///
    /// # Returns
    /// The replaced message list, or a missing-variable error
    ///
    /// # Errors
    /// Returns an error if any message has a variable with no matching value in `variables`
    pub fn format(&self, variables: &HashMap<&str, &str>) -> Result<Vec<Message>, PromptsError> {
        self.format_with(variables)
    }

    /// Renders one concrete message: its `content` and every ordered text
    /// `content_parts` entry, in place, so the two representations cannot
    /// diverge.
    fn render_message<V: crate::template_parser::TemplateVars>(
        index: usize,
        msg: &Message,
        segments: &[TemplateSegment],
        part_segments: &[Vec<TemplateSegment>],
        variables: &V,
    ) -> Result<Message, PromptsError> {
        let role = role_name(&msg.message_type);
        let content =
            format_template_vars(&msg.content, segments, variables).map_err(|source| {
                PromptsError::MessageFormat {
                    index,
                    role,
                    source: Box::new(source),
                }
            })?;
        let mut formatted = msg.clone();
        formatted.content = content;
        for (part, part_segment) in formatted.content_parts.iter_mut().zip(part_segments) {
            if let ContentPart::Text { text } = part {
                *text = format_template_vars(text, part_segment, variables).map_err(|source| {
                    PromptsError::MessageFormat {
                        index,
                        role,
                        source: Box::new(source),
                    }
                })?;
            }
        }
        Ok(formatted)
    }

    /// Formats from any [`TemplateVars`] source (borrowed or owned), so the
    /// `Runnable::invoke` path — which holds an owned `HashMap<String, String>` —
    /// need not build an intermediate `HashMap<&str, &str>` per call.
    ///
    /// Message placeholders are treated as empty on this path (no message is
    /// emitted); use [`format_with_messages`](Self::format_with_messages) to
    /// fill them.
    fn format_with<V: TemplateVars>(&self, variables: &V) -> Result<Vec<Message>, PromptsError> {
        let layered = LayeredVars {
            primary: variables,
            fallback: &self.defaults,
        };
        let mut out = Vec::with_capacity(self.messages.len());
        for (index, (((msg, segments), part_segments), placeholder)) in self
            .messages
            .iter()
            .zip(&self.segments)
            .zip(&self.part_segments)
            .zip(&self.placeholders)
            .enumerate()
        {
            if placeholder.is_some() {
                continue;
            }
            // The cause is preserved as the error source, and the message's
            // position as fields, instead of being flattened into a
            // `MissingVariable` whose payload was a prose sentence rather
            // than a variable name.
            out.push(Self::render_message(
                index,
                msg,
                segments,
                part_segments,
                &layered,
            )?);
        }
        Ok(out)
    }

    /// Renders the template, filling message placeholders from
    /// [`ChatPromptInput::messages`] and substituting variables from
    /// [`ChatPromptInput::variables`].
    ///
    /// A placeholder with no matching entry renders as empty. Pre-filled
    /// [`partial`](Self::partial) variables are used when the input omits them.
    ///
    /// # Errors
    /// Returns the same error `format` would for a message that cannot be
    /// rendered (a missing variable), wrapped in
    /// [`PromptsError::MessageFormat`].
    pub fn format_with_messages(
        &self,
        input: &ChatPromptInput,
    ) -> Result<Vec<Message>, PromptsError> {
        let layered = LayeredVars {
            primary: &input.variables,
            fallback: &self.defaults,
        };
        let mut out = Vec::with_capacity(self.messages.len());
        for (index, (((msg, segments), part_segments), placeholder)) in self
            .messages
            .iter()
            .zip(&self.segments)
            .zip(&self.part_segments)
            .zip(&self.placeholders)
            .enumerate()
        {
            if let Some(name) = placeholder {
                if let Some(messages) = input.messages.get(name) {
                    out.extend(messages.iter().cloned());
                }
                continue;
            }
            out.push(Self::render_message(
                index,
                msg,
                segments,
                part_segments,
                &layered,
            )?);
        }
        Ok(out)
    }

    /// Returns all variable names the template needs
    ///
    /// For a `partial` template these are still the template's full variables;
    /// use [`unfilled_variables`](Self::unfilled_variables) for the names a
    /// render must still supply.
    ///
    /// # Returns
    /// The variable-name list (deduplicated, in message-then-appearance order)
    pub fn variables(&self) -> Vec<String> {
        let mut all = Vec::new();
        for (segments, part_segments) in self.segments.iter().zip(&self.part_segments) {
            all.extend(template_variables(segments));
            for part in part_segments {
                all.extend(template_variables(part));
            }
        }
        dedup_in_order(&all)
    }

    /// Variable names the template uses that [`partial`](Self::partial) has not
    /// pre-filled — the set a later render must still supply.
    pub fn unfilled_variables(&self) -> Vec<String> {
        self.variables()
            .into_iter()
            .filter(|name| !self.defaults.contains_key(name))
            .collect()
    }

    /// Compares the template's variables against the ones a caller would supply.
    ///
    /// Variables pre-filled by [`partial`](Self::partial) are not required from
    /// the caller, so they are excluded from the comparison.
    ///
    /// Use this at construction time to check a caller's variable map before
    /// formatting, and to see variables the template will ignore (see
    /// [`VariableDiff`] for why that direction matters).
    pub fn variable_diff<'a, I>(&self, supplied: I) -> VariableDiff
    where
        I: IntoIterator<Item = &'a str>,
    {
        diff_variables(&self.unfilled_variables(), supplied)
    }

    /// Formats the template, refusing malformed placeholders and unused
    /// variables as well as missing ones.
    ///
    /// [`format`](Self::format) is lenient in two ways that hide mistakes: a
    /// stray `{` is emitted as literal text, and a supplied variable no message
    /// uses is ignored. This variant fails on both — use it where the template
    /// and its callers are both under your control and a typo should fail fast.
    /// A missing variable produces exactly the error `format` would, wrapped in
    /// [`PromptsError::MessageFormat`] with the offending message's index.
    ///
    /// # Errors
    /// Returns [`PromptsError::MalformedTemplate`] for a malformed placeholder,
    /// [`PromptsError::MissingVariable`] for an unsupplied template variable, or
    /// [`PromptsError::UnusedVariables`] when the caller supplied extras.
    pub fn format_strict(
        &self,
        variables: &HashMap<&str, &str>,
    ) -> Result<Vec<Message>, PromptsError> {
        self.validate()?;
        self.variable_diff(variables.keys().copied())
            .require_exact(&self.to_string())?;
        self.format(variables)
    }

    /// Returns the raw message templates.
    ///
    /// Placeholders appear as empty `Human` messages; use
    /// [`placeholder_names`](Self::placeholder_names) to identify their slots.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Strictly validates that every message's placeholders are well-formed,
    /// returning an error on the first malformed one. See
    /// [`PromptTemplate::validate`](crate::PromptTemplate::validate) for the
    /// lenient-vs-strict rationale.
    ///
    /// # Errors
    /// Returns an error describing the first malformed placeholder, if any
    pub fn validate(&self) -> Result<(), PromptsError> {
        for (msg, part_segments) in self.messages.iter().zip(&self.part_segments) {
            validate_template(&msg.content)?;
            for (part, _) in msg.content_parts.iter().zip(part_segments) {
                if let ContentPart::Text { text } = part {
                    validate_template(text)?;
                }
            }
        }
        Ok(())
    }

    /// Quickly creates a template from a message array
    ///
    /// # Example
    /// ```ignore
    /// let template = ChatPromptTemplate::from_messages([
    ///     Message::system("You are a {role} assistant."),
    ///     Message::human("{question}"),
    /// ]);
    /// ```
    pub fn from_messages(messages: impl Into<Vec<Message>>) -> Self {
        Self::new(messages.into())
    }
}

// Runnable form: lets the prompt join an LCEL chain, so `prompt.pipe(llm)` works.
// Receives an owned variable map (HashMap<String, String>) and formats straight from it
// via `format_with`, avoiding a per-call ref-map allocation.
#[async_trait]
impl Runnable<HashMap<String, String>, Vec<Message>> for ChatPromptTemplate {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: HashMap<String, String>,
        _config: Option<RunnableConfig>,
    ) -> Result<Vec<Message>, LcelError> {
        self.format_with(&input)
            .map_err(|e| LcelError::Chain(e.to_string()))
    }
}

/// Bridge for `RunnableParallel` / `RunnableAssign` (`HashMap<String, Value>`).
#[async_trait]
impl Runnable<HashMap<String, serde_json::Value>, Vec<Message>> for ChatPromptTemplate {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: HashMap<String, serde_json::Value>,
        _config: Option<RunnableConfig>,
    ) -> Result<Vec<Message>, LcelError> {
        let input: HashMap<String, String> = input
            .into_iter()
            .map(|(key, value)| {
                let value = match value {
                    serde_json::Value::String(text) => text,
                    other => other.to_string(),
                };
                (key, value)
            })
            .collect();
        <Self as Runnable<HashMap<String, String>, Vec<Message>>>::invoke(self, input, None).await
    }
}

/// Message-carrying render input (see [`ChatPromptInput`]). Lets a chain whose
/// items carry both variables and message history fill placeholders.
#[async_trait]
impl Runnable<ChatPromptInput, Vec<Message>> for ChatPromptTemplate {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: ChatPromptInput,
        _config: Option<RunnableConfig>,
    ) -> Result<Vec<Message>, LcelError> {
        self.format_with_messages(&input)
            .map_err(|e| LcelError::Chain(e.to_string()))
    }
}

impl std::fmt::Display for ChatPromptTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (msg, placeholder) in self.messages.iter().zip(&self.placeholders) {
            match placeholder {
                Some(name) => writeln!(f, "{}: [messages: {name}]", role_name(&msg.message_type))?,
                None => writeln!(f, "{}: {}", role_name(&msg.message_type), msg.content)?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_chat_template() {
        let template = ChatPromptTemplate::new(vec![
            Message::system("You are a {role} assistant."),
            Message::human("Hello, I am {name}."),
        ]);

        let mut vars = HashMap::new();
        vars.insert("role", "programming");
        vars.insert("name", "Alice");

        let messages = template.format(&vars).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "You are a programming assistant.");
        assert_eq!(messages[1].content, "Hello, I am Alice.");
        // Non-content fields should be preserved (Q4: no more manual per-field cloning)
        assert!(matches!(
            messages[0].message_type,
            lc_schema::MessageType::System
        ));
        assert!(matches!(
            messages[1].message_type,
            lc_schema::MessageType::Human
        ));
    }

    #[test]
    fn test_from_messages() {
        let template = ChatPromptTemplate::from_messages([
            Message::system("系统消息"),
            Message::human("用户消息"),
        ]);

        assert_eq!(template.messages().len(), 2);
    }

    #[test]
    fn test_get_variables() {
        let template = ChatPromptTemplate::new(vec![
            Message::system("你是一个{role}，专精于{domain}。"),
            Message::human("我是{name}，请问{question}"),
        ]);

        let vars = template.variables();
        assert!(vars.contains(&"role".to_string()));
        assert!(vars.contains(&"domain".to_string()));
        assert!(vars.contains(&"name".to_string()));
        assert!(vars.contains(&"question".to_string()));
    }

    #[test]
    fn test_missing_variable() {
        let template = ChatPromptTemplate::new(vec![Message::human("你好，{name}！今天是{day}。")]);

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        let result = template.format(&vars);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("day"));
    }

    #[test]
    fn test_escaped_braces_in_message() {
        let template = ChatPromptTemplate::new(vec![Message::system(
            "请输出 JSON: {{\"key\": \"{value}\"}}",
        )]);

        let mut vars = HashMap::new();
        vars.insert("value", "v");

        let messages = template.format(&vars).unwrap();
        assert_eq!(messages[0].content, "请输出 JSON: {\"key\": \"v\"}");
    }

    #[test]
    fn test_content_parts_variables_are_discovered_and_substituted_in_order() {
        let msg = Message::human("{intro}").with_content_parts(vec![
            ContentPart::Text {
                text: "Hello {name},".to_string(),
            },
            ContentPart::Image {
                image: lc_schema::ImageContent::from_url("https://example.com/i.png"),
            },
            ContentPart::Text {
                text: "{question}".to_string(),
            },
        ]);
        let template = ChatPromptTemplate::new(vec![msg]);

        // Discovery covers content first, then ordered text parts.
        assert_eq!(template.variables(), ["intro", "name", "question"]);

        let mut vars = HashMap::new();
        vars.insert("intro", "Preamble");
        vars.insert("name", "Alice");
        vars.insert("question", "How are you?");
        let messages = template.format(&vars).unwrap();

        assert_eq!(messages[0].content, "Preamble");
        assert_eq!(messages[0].content_parts.len(), 3);
        assert!(matches!(
            &messages[0].content_parts[0],
            ContentPart::Text { text } if text == "Hello Alice,"
        ));
        assert!(matches!(
            &messages[0].content_parts[1],
            ContentPart::Image { .. }
        ));
        assert!(matches!(
            &messages[0].content_parts[2],
            ContentPart::Text { text } if text == "How are you?"
        ));
    }

    #[test]
    fn test_missing_variable_in_content_part_is_located() {
        let msg = Message::human("plain").with_content_parts(vec![ContentPart::Text {
            text: "{day}".to_string(),
        }]);
        let template = ChatPromptTemplate::new(vec![msg]);

        match template.format(&HashMap::new()).unwrap_err() {
            PromptsError::MessageFormat {
                index,
                role,
                source,
            } => {
                assert_eq!(index, 0);
                assert_eq!(role, "Human");
                assert!(matches!(*source, PromptsError::MissingVariable(ref v) if v == "day"));
            }
            other => panic!("expected MessageFormat, got {other:?}"),
        }
    }

    #[test]
    fn test_multimodal_fields_preserved_on_format() {
        let msg = Message::human_with_image("{question}", "https://example.com/i.png");
        let template = ChatPromptTemplate::new(vec![msg]);

        let mut vars = HashMap::new();
        vars.insert("question", "看这张图");

        let messages = template.format(&vars).unwrap();
        assert_eq!(messages[0].content, "看这张图");
        assert_eq!(messages[0].images.len(), 1);
        assert_eq!(messages[0].images[0].url, "https://example.com/i.png");
    }

    // ---- T2: error provenance, deterministic order, variable diff ----

    #[test]
    fn test_error_keeps_the_cause_and_locates_the_message() {
        // `day` is missing from message 1. The error must say which message, and
        // the underlying error must still be reachable as the source — before,
        // both were flattened into a `MissingVariable` payload that was a prose
        // sentence instead of a variable name.
        let template = ChatPromptTemplate::new(vec![
            Message::system("System"),
            Message::human("你好，{name}！今天是{day}。"),
        ]);

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        match template.format(&vars).unwrap_err() {
            PromptsError::MessageFormat {
                index,
                role,
                source,
            } => {
                assert_eq!(index, 1);
                assert_eq!(role, "Human");
                assert!(matches!(*source, PromptsError::MissingVariable(ref v) if v == "day"));
            }
            other => panic!("expected MessageFormat, got {other:?}"),
        }
    }

    #[test]
    fn test_error_source_is_exposed_as_the_std_error_source() {
        use std::error::Error;

        let template = ChatPromptTemplate::new(vec![Message::human("{day}")]);
        let err = template.format(&HashMap::new()).unwrap_err();

        let source = err.source().expect("cause should be reachable");
        assert!(source.to_string().contains("day"), "got: {source}");
    }

    #[test]
    fn test_variables_are_in_message_then_appearance_order() {
        // regression: a HashSet-backed implementation returned these in
        // arbitrary order, which made the list unusable for a stable diff
        let template = ChatPromptTemplate::new(vec![
            Message::system("{role} {domain}"),
            Message::human("{name} {role}"),
        ]);

        assert_eq!(template.variables(), ["role", "domain", "name"]);
    }

    #[test]
    fn test_variable_diff_reports_both_directions() {
        let template = ChatPromptTemplate::new(vec![Message::human("{name} {day}")]);
        let diff = template.variable_diff(["name", "typo"]);

        assert_eq!(diff.missing, vec!["day".to_string()]);
        assert_eq!(diff.unused, vec!["typo".to_string()]);
    }

    #[test]
    fn test_format_strict_accepts_an_exact_match() {
        let template = ChatPromptTemplate::new(vec![Message::human("你好，{name}！")]);
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        let messages = template.format_strict(&vars).unwrap();
        assert_eq!(messages[0].content, "你好，Alice！");
    }

    #[test]
    fn test_format_strict_rejects_unused_variables() {
        let template = ChatPromptTemplate::new(vec![Message::human("你好，{name}！")]);
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        vars.insert("nmae", "Alice");

        // lenient format ignores the typo; strict mode names it
        assert!(template.format(&vars).is_ok());
        assert!(matches!(
            template.format_strict(&vars).unwrap_err(),
            PromptsError::UnusedVariables { .. }
        ));
    }

    // ---- partial variables ----

    #[test]
    fn test_partial_prefills_variables_for_later_renders() {
        let template = ChatPromptTemplate::new(vec![
            Message::system("You are a {role} assistant."),
            Message::human("Hello, I am {name}."),
        ])
        .partial(HashMap::from([(
            "role".to_string(),
            "programming".to_string(),
        )]));

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        let messages = template.format(&vars).unwrap();

        assert_eq!(messages[0].content, "You are a programming assistant.");
        assert_eq!(messages[1].content, "Hello, I am Alice.");
        assert_eq!(template.unfilled_variables(), ["name"]);
    }

    // ---- message placeholders ----

    #[test]
    fn test_with_placeholder_appends_a_slot() {
        let template = ChatPromptTemplate::new(vec![Message::system("System")])
            .with_placeholder("history")
            .with_placeholder("docs");

        assert_eq!(template.placeholder_names(), ["history", "docs"]);
        assert_eq!(template.messages().len(), 3);
    }

    #[test]
    fn test_message_template_placeholder_api() {
        let template = ChatPromptTemplate::from_templates(vec![
            MessageTemplate::new(Message::system("System")),
            MessageTemplate::placeholder("history"),
        ]);

        assert_eq!(template.placeholder_names(), ["history"]);
        assert_eq!(
            template.messages()[1].message_type,
            lc_schema::MessageType::Human
        );
    }

    #[test]
    fn test_plain_variable_render_treats_placeholder_as_empty() {
        let template = ChatPromptTemplate::new(vec![Message::human("Hello, {name}.")])
            .with_placeholder("history");

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        let messages = template.format(&vars).unwrap();

        // Only the non-placeholder message is emitted.
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "Hello, Alice.");
    }

    #[test]
    fn test_format_with_messages_fills_the_placeholder() {
        let template = ChatPromptTemplate::new(vec![
            Message::system("You are an assistant."),
            Message::human("Hello, {name}."),
        ])
        .with_placeholder("history")
        .with_placeholder("docs");

        let input = ChatPromptInput::new()
            .with_var("name", "Alice")
            .with_messages(
                "history",
                vec![
                    Message::human("previous question"),
                    Message::ai("previous answer"),
                ],
            );

        let messages = template.format_with_messages(&input).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].content, "You are an assistant.");
        assert_eq!(messages[2].content, "previous question");
        assert_eq!(messages[3].content, "previous answer");
        // `docs` was not supplied → rendered as empty.
    }

    #[test]
    fn test_format_with_messages_honours_partial_variables() {
        let template = ChatPromptTemplate::new(vec![Message::human("Hello, {name}.")])
            .partial(HashMap::from([("name".to_string(), "Alice".to_string())]))
            .with_placeholder("history");

        let input = ChatPromptInput::new().with_messages("history", vec![Message::ai("hi")]);
        let messages = template.format_with_messages(&input).unwrap();

        assert_eq!(messages[0].content, "Hello, Alice.");
        assert_eq!(messages[1].content, "hi");
    }

    #[test]
    fn test_format_strict_rejects_malformed_placeholders() {
        // lenient format emits the stray `{`; strict mode refuses it
        let template = ChatPromptTemplate::new(vec![Message::human("x {name")]);
        let mut vars = HashMap::new();
        vars.insert("name", "N");

        assert!(template.format(&vars).is_ok());
        assert!(matches!(
            template.format_strict(&vars).unwrap_err(),
            PromptsError::MalformedTemplate(_)
        ));
    }
}

// crates/lc-prompts/src/prompt_template.rs
//! Simple string template

use crate::error::PromptsError;
use crate::template_parser::{
    format_template_vars, parse_template, template_variables, validate_template, LayeredVars,
    TemplateSegment, TemplateVars,
};
use crate::validation::{diff_variables, VariableDiff};
use async_trait::async_trait;
use lc_core::runnables::{LcelError, Runnable, RunnableConfig};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Selects how a [`PromptTemplate`] renders its source string.
///
/// [`Renderer::Braces`] is the default `{variable}` renderer. [`Renderer::Jinja`]
/// renders with Jinja2 syntax (`{{ variable }}`) via `minijinja`; it is only
/// functional when the crate is built with the `jinja` feature (the variant
/// always exists so call sites remain feature-agnostic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Renderer {
    /// Built-in `{variable}` substitution (`{{`/`}}` escape literal braces).
    #[default]
    Braces,
    /// Jinja2 / Mustache-style rendering via `minijinja` (requires the `jinja`
    /// feature).
    Jinja,
}

/// Prompt template
///
/// A template using `{variable}` format with variable substitution; `{{` and `}}` escape
/// literal braces.
///
/// The template is **parsed once** at construction and the parsed segment list is
/// cached on the instance, so every subsequent [`format`](Self::format) /
/// [`Runnable::invoke`] render is an O(template-length) substitution with no re-parse.
/// A per-instance render counter lets you observe how often a template actually ran
/// (see [`render_count`](Self::render_count)).
#[derive(Debug)]
pub struct PromptTemplate {
    template: String,
    segments: Vec<TemplateSegment>,
    /// 0.27.0 L267: number of successful renders. Atomic so the counter bumps
    /// through `&self` methods *and* the instance stays `Send + Sync` (shared
    /// via the template cache and across an async runtime).
    renders: AtomicU64,
    /// Variables pre-filled by [`partial`](Self::partial); consulted when the
    /// caller's map does not supply a name.
    defaults: HashMap<String, String>,
    /// How the template is rendered (braces by default, Jinja when selected).
    renderer: Renderer,
}

impl PromptTemplate {
    /// Creates a new prompt template
    ///
    /// # Arguments
    /// * `template` - Template string, using `{variable}` markers
    ///
    /// # Example
    /// ```ignore
    /// let template = PromptTemplate::new("Hello, {name}! Today is {day}.");
    /// let mut vars = HashMap::new();
    /// vars.insert("name", "Alice");
    /// vars.insert("day", "Monday");
    /// let result = template.format(&vars).unwrap();
    /// ```
    pub fn new(template: impl Into<String>) -> Self {
        let template = template.into();
        let segments = parse_template(&template);
        Self {
            template,
            segments,
            renders: AtomicU64::new(0),
            defaults: HashMap::new(),
            renderer: Renderer::Braces,
        }
    }

    /// Returns a copy of this template with `variables` pre-filled.
    ///
    /// The receiver is left unchanged (templates are shared through
    /// [`PromptTemplateCache`] and across an async runtime); the returned
    /// template renders with the supplied values whenever a later call omits
    /// them. Values explicitly passed to [`format`](Self::format) still win.
    ///
    /// # Example
    /// ```ignore
    /// let template = PromptTemplate::new("Hello, {name}! Today is {day}.").partial(
    ///     HashMap::from([("day".to_string(), "Monday".to_string())])
    /// );
    /// let mut vars = HashMap::new();
    /// vars.insert("name", "Alice");
    /// assert_eq!(template.format(&vars).unwrap(), "Hello, Alice! Today is Monday.");
    /// ```
    pub fn partial(&self, variables: HashMap<String, String>) -> PromptTemplate {
        let mut defaults = self.defaults.clone();
        defaults.extend(variables);
        PromptTemplate {
            template: self.template.clone(),
            segments: self.segments.clone(),
            renders: AtomicU64::new(0),
            defaults,
            renderer: self.renderer,
        }
    }

    /// The variables pre-filled by [`partial`](Self::partial).
    pub fn partial_variables(&self) -> &HashMap<String, String> {
        &self.defaults
    }

    /// Selects the renderer for this template.
    ///
    /// [`Renderer::Braces`] is the default. [`Renderer::Jinja`] requires the
    /// `jinja` feature; selecting it without the feature is allowed, but
    /// rendering then returns [`PromptsError::RendererUnavailable`].
    ///
    /// # Example
    /// ```ignore
    /// let template = PromptTemplate::new("Hello, {{ name }}!").with_renderer(Renderer::Jinja);
    /// ```
    pub fn with_renderer(mut self, renderer: Renderer) -> Self {
        self.renderer = renderer;
        self
    }

    /// Returns the renderer this template was configured with.
    pub fn renderer(&self) -> Renderer {
        self.renderer
    }

    /// Formats the template, replacing all variables
    ///
    /// # Arguments
    /// * `variables` - Variable mapping
    ///
    /// # Returns
    /// The replaced string, or a missing-variable error
    ///
    /// # Errors
    /// Returns an error if the template has a variable with no matching value in `variables`
    pub fn format(&self, variables: &HashMap<&str, &str>) -> Result<String, PromptsError> {
        let out = self.render(variables);
        if out.is_ok() {
            self.renders.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// Renders with any [`TemplateVars`] source through the configured
    /// [`renderer`](Self::renderer), layering the `partial` defaults underneath
    /// the caller's values on both paths.
    fn render<V: TemplateVars + ?Sized>(&self, variables: &V) -> Result<String, PromptsError> {
        match self.renderer {
            Renderer::Braces => {
                let layered = LayeredVars {
                    primary: variables,
                    fallback: &self.defaults,
                };
                format_template_vars(&self.template, &self.segments, &layered)
            }
            Renderer::Jinja => self.render_jinja(variables),
        }
    }

    /// Jinja2 render path: defaults are written first, caller variables override
    /// them, and the merged map is handed to `minijinja`.
    #[cfg(feature = "jinja")]
    fn render_jinja<V: TemplateVars + ?Sized>(
        &self,
        variables: &V,
    ) -> Result<String, PromptsError> {
        let mut context = self.defaults.clone();
        variables.extend_into(&mut context);

        let mut env = minijinja::Environment::new();
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Strict);
        env.render_str(&self.template, &context)
            .map_err(|e| PromptsError::RenderError(e.to_string()))
    }

    /// Without the `jinja` feature the variant is still selectable, but render
    /// calls fail loudly rather than silently falling back to braces (Jinja
    /// syntax would otherwise render as literal text).
    #[cfg(not(feature = "jinja"))]
    fn render_jinja<V: TemplateVars + ?Sized>(
        &self,
        _variables: &V,
    ) -> Result<String, PromptsError> {
        Err(PromptsError::RendererUnavailable("jinja"))
    }

    /// Names referenced by a Jinja template, in deterministic (sorted) order.
    #[cfg(feature = "jinja")]
    fn jinja_variable_names(&self) -> Vec<String> {
        let env = minijinja::Environment::new();
        match env.template_from_str(&self.template) {
            Ok(template) => {
                // `true` also reports variables used inside nested blocks.
                let mut names: Vec<String> =
                    template.undeclared_variables(true).into_iter().collect();
                names.sort();
                names
            }
            Err(_) => Vec::new(),
        }
    }

    /// Without `jinja`, the template cannot be introspected, so no variables are
    /// reported.
    #[cfg(not(feature = "jinja"))]
    fn jinja_variable_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Number of times this template has rendered successfully (hist of
    /// `format`, `format_strict` and `Runnable::invoke`). A gauge you can poll
    /// to see how often a hot template actually ran, independent of construction.
    pub fn render_count(&self) -> u64 {
        self.renders.load(Ordering::Relaxed)
    }

    /// Resets the render counter to zero.
    pub fn reset_render_count(&self) {
        self.renders.store(0, Ordering::Relaxed);
    }

    /// Returns all variable names the template needs
    ///
    /// For a `partial` template these are still the template's full variables;
    /// use [`unfilled_variables`](Self::unfilled_variables) for the names a
    /// render must still supply.
    ///
    /// # Returns
    /// The variable-name list
    pub fn variables(&self) -> Vec<String> {
        match self.renderer {
            Renderer::Braces => template_variables(&self.segments),
            Renderer::Jinja => self.jinja_variable_names(),
        }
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
    /// stray `{` is emitted as literal text, and a supplied variable the
    /// template never uses is ignored. This variant fails on both — use it where
    /// a template and its callers are both under your control and a typo should
    /// fail fast. A missing variable produces exactly the error `format` would.
    ///
    /// For the Jinja renderer the exact-set check is skipped: variable
    /// introspection is best-effort (and unavailable without the `jinja`
    /// feature). Syntax validation and strict undefined-variable rendering still
    /// apply on that path.
    ///
    /// # Errors
    /// Returns [`PromptsError::MalformedTemplate`] for a malformed placeholder,
    /// [`PromptsError::MissingVariable`] for an unsupplied template variable, or
    /// [`PromptsError::UnusedVariables`] when the caller supplied extras.
    pub fn format_strict(&self, variables: &HashMap<&str, &str>) -> Result<String, PromptsError> {
        self.validate()?;
        // Jinja variable introspection is best-effort (and unavailable without
        // the feature), so exact-set checking stays on the fully parsed braces
        // path. The Jinja path still validates syntax and renders strictly.
        if self.renderer == Renderer::Braces {
            self.variable_diff(variables.keys().copied())
                .require_exact(&self.template)?;
        }
        self.format(variables)
    }

    /// Returns the raw template string
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Strictly validates that every placeholder is well-formed, returning an
    /// error on the first malformed one (`{` with no matching `}`, or an invalid
    /// variable name inside braces).
    ///
    /// `new` parses leniently — stray `{`/`}` fall back to literal text, which
    /// is desirable for templates that legitimately contain braces (JSON, code).
    /// Call this at construction time when a template typo should fail fast
    /// instead of emitting a stray `{` into a prompt.
    ///
    /// # Errors
    /// Returns an error describing the first malformed placeholder, if any
    pub fn validate(&self) -> Result<(), PromptsError> {
        match self.renderer {
            Renderer::Braces => validate_template(&self.template),
            Renderer::Jinja => self.validate_jinja(),
        }
    }

    /// Compiles the Jinja template to surface syntax errors at construction
    /// time, mirroring the braces `validate`.
    #[cfg(feature = "jinja")]
    fn validate_jinja(&self) -> Result<(), PromptsError> {
        let env = minijinja::Environment::new();
        env.template_from_str(&self.template)
            .map(|_| ())
            .map_err(|e| PromptsError::MalformedTemplate(e.to_string()))
    }

    #[cfg(not(feature = "jinja"))]
    fn validate_jinja(&self) -> Result<(), PromptsError> {
        Err(PromptsError::RendererUnavailable("jinja"))
    }
}

impl std::fmt::Display for PromptTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.template)
    }
}

// Runnable form: lets the prompt join an LCEL chain, so `prompt.pipe(...)` works.
// Receives an owned variable map (HashMap<String, String>) and formats straight
// from it via `format_template_vars`, avoiding a per-call ref-map allocation.
// Same as `ChatPromptTemplate`; errors go through `LcelError::Chain`.
#[async_trait]
impl Runnable<HashMap<String, String>, String> for PromptTemplate {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: HashMap<String, String>,
        _config: Option<RunnableConfig>,
    ) -> Result<String, LcelError> {
        let out = self
            .render(&input)
            .map_err(|e| LcelError::Chain(e.to_string()));
        if out.is_ok() {
            self.renders.fetch_add(1, Ordering::Relaxed);
        }
        out
    }
}

/// Bridge for `RunnableParallel` / `RunnableAssign`, which produce
/// `HashMap<String, Value>`: non-string values are rendered as JSON instead of
/// failing the pipeline at type-check time.
#[async_trait]
impl Runnable<HashMap<String, serde_json::Value>, String> for PromptTemplate {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: HashMap<String, serde_json::Value>,
        _config: Option<RunnableConfig>,
    ) -> Result<String, LcelError> {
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
        <Self as Runnable<HashMap<String, String>, String>>::invoke(self, input, None).await
    }
}

/// A source-keyed cache of [`PromptTemplate`] instances.
///
/// Constructing the same template string twice normally re-parses it each time.
/// [`PromptTemplateCache::get_or_insert`] parses once per unique template and
/// hands back the shared [`Arc`], so a hot prompt that is continuously rebuilt
/// pays the parse cost once and keeps one shared render counter. The cache is
/// bounded (default 1024 distinct templates, FIFO-ish eviction) so a long-lived
/// process cannot grow it without limit; [`clear`](Self::clear) still resets it.
#[derive(Debug)]
pub struct PromptTemplateCache {
    inner: RwLock<HashMap<String, Arc<PromptTemplate>>>,
    max_entries: usize,
}

/// Default cap on distinct cached templates.
const DEFAULT_MAX_PROMPT_CACHE_ENTRIES: usize = 1024;

impl Default for PromptTemplateCache {
    fn default() -> Self {
        Self {
            inner: RwLock::new(HashMap::new()),
            max_entries: DEFAULT_MAX_PROMPT_CACHE_ENTRIES,
        }
    }
}

impl PromptTemplateCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of distinct templates retained (<=0 clamps to 1).
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries.max(1);
        self
    }

    /// Returns the cached template for `template`, or parses-and-caches it.
    ///
    /// Two calls with the same source string yield the same [`Arc`]: subsequent
    /// renders share one parsed segment list and one render counter.
    pub fn get_or_insert(&self, template: impl Into<String>) -> Arc<PromptTemplate> {
        let template = template.into();
        if let Some(t) = self
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&template)
        {
            return Arc::clone(t);
        }
        // Parse outside the write lock so concurrent first-renderers of
        // different templates don't serialize on template parsing.
        let instance = Arc::new(PromptTemplate::new(template.clone()));
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if guard.len() >= self.max_entries && !guard.contains_key(&template) {
            if let Some(oldest) = guard.keys().next().cloned() {
                guard.remove(&oldest);
            }
        }
        guard.entry(template).or_insert(instance).clone()
    }

    /// Number of distinct templates currently cached.
    pub fn len(&self) -> usize {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether the cache holds no templates.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Evicts every cached template (their render counters are discarded too).
    pub fn clear(&self) {
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_template() {
        let template = PromptTemplate::new("你好，{name}！");
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        let result = template.format(&vars).unwrap();
        assert_eq!(result, "你好，Alice！");
    }

    #[test]
    fn test_multiple_variables() {
        let template = PromptTemplate::new("{greeting}，{name}！今天是{day}。");
        let mut vars = HashMap::new();
        vars.insert("greeting", "Good morning");
        vars.insert("name", "Bob");
        vars.insert("day", "Monday");

        let result = template.format(&vars).unwrap();
        assert_eq!(result, "Good morning，Bob！今天是Monday。");
    }

    #[test]
    fn test_missing_variable() {
        let template = PromptTemplate::new("Hello, {name}! Today is {day}.");
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        let result = template.format(&vars);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("day"));
    }

    #[test]
    fn test_get_variables() {
        let template = PromptTemplate::new("{a}, {b}, {c}");
        let vars = template.variables();
        assert_eq!(vars, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_escaped_braces() {
        let template = PromptTemplate::new("{{literal}} {name} }}");
        let mut vars = HashMap::new();
        vars.insert("name", "N");

        let result = template.format(&vars).unwrap();
        assert_eq!(result, "{literal} N }");
    }

    #[test]
    fn test_non_ascii_variable_name() {
        let template = PromptTemplate::new("Hello, {café}!");
        let mut vars = HashMap::new();
        vars.insert("café", "Alice");

        let result = template.format(&vars).unwrap();
        assert_eq!(result, "Hello, Alice!");
    }

    #[test]
    fn test_validate_well_formed_ok() {
        // valid names + escaped braces → no malformed placeholders
        let template = PromptTemplate::new("a {x} {{literal}} b");
        assert!(template.validate().is_ok());
    }

    #[test]
    fn test_validate_malformed_errors() {
        // unclosed placeholder is flagged by validate, even though format
        // would fall back to literal text
        let template = PromptTemplate::new("x {name");
        let err = template.validate().unwrap_err();
        assert!(err.to_string().contains("unclosed"));
    }

    // ---- T2: variable diff and strict formatting ----

    #[test]
    fn test_variable_diff_reports_both_directions() {
        let template = PromptTemplate::new("{a} {b}");
        let diff = template.variable_diff(["a", "typo"]);

        assert_eq!(diff.missing, vec!["b".to_string()]);
        assert_eq!(diff.unused, vec!["typo".to_string()]);
        assert!(!diff.is_empty());
    }

    #[test]
    fn test_variable_diff_is_empty_for_an_exact_match() {
        let template = PromptTemplate::new("{a} {b} {a}");
        assert!(template.variable_diff(["b", "a"]).is_empty());
    }

    #[test]
    fn test_format_strict_accepts_an_exact_match() {
        let template = PromptTemplate::new("你好，{name}！");
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        assert_eq!(template.format_strict(&vars).unwrap(), "你好，Alice！");
    }

    #[test]
    fn test_format_strict_rejects_unused_variables() {
        // lenient `format` silently ignores the typo; strict mode names it
        let template = PromptTemplate::new("你好，{name}！");
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        vars.insert("nmae", "Alice");

        assert!(template.format(&vars).is_ok());
        match template.format_strict(&vars).unwrap_err() {
            PromptsError::UnusedVariables { variables, .. } => {
                assert_eq!(variables, vec!["nmae".to_string()]);
            }
            other => panic!("expected UnusedVariables, got {other:?}"),
        }
    }

    #[test]
    fn test_format_strict_reports_a_missing_variable_like_format() {
        let template = PromptTemplate::new("Hello, {name}! Today is {day}.");
        let mut vars = HashMap::new();
        vars.insert("name", "Alice");

        let strict = template.format_strict(&vars).unwrap_err();
        let lenient = template.format(&vars).unwrap_err();

        // same variant, same variable — strict mode is a drop-in replacement
        assert!(matches!(strict, PromptsError::MissingVariable(ref v) if v == "day"));
        assert_eq!(strict.to_string(), lenient.to_string());
    }

    #[test]
    fn test_format_strict_rejects_malformed_placeholders() {
        let template = PromptTemplate::new("x {name");
        let mut vars = HashMap::new();
        vars.insert("name", "N");

        assert!(matches!(
            template.format_strict(&vars).unwrap_err(),
            PromptsError::MalformedTemplate(_)
        ));
    }

    #[tokio::test]
    async fn test_runnable_invoke() {
        let template = PromptTemplate::new("你好，{name}！");
        let mut vars = HashMap::new();
        vars.insert("name".to_string(), "Alice".to_string());

        let result = template.invoke(vars, None).await.unwrap();
        assert_eq!(result, "你好，Alice！");
    }

    #[tokio::test]
    async fn test_runnable_pipe() {
        use lc_core::runnables::{RunnableExt, RunnableLambda};

        let template = PromptTemplate::new("你好，{name}！");
        let chain = template.pipe(RunnableLambda::new_sync(|s: String| s.contains("Alice")));

        let mut vars = HashMap::new();
        vars.insert("name".to_string(), "Alice".to_string());
        let result = chain.invoke(vars, None).await.unwrap();
        assert!(result);
    }

    // ---- L267: render stats + template cache ----

    #[test]
    fn test_render_count_tracks_successful_renders() {
        let template = PromptTemplate::new("你好，{name}！");
        assert_eq!(template.render_count(), 0);

        let mut ok_vars = HashMap::new();
        ok_vars.insert("name", "Alice");
        template.format(&ok_vars).unwrap();
        template.format(&ok_vars).unwrap();
        assert_eq!(template.render_count(), 2);

        // A failed render (missing variable) is not counted.
        let mut bad_vars = HashMap::new();
        bad_vars.insert("name", "Alice");
        template.format(&bad_vars).unwrap(); // still ok
        let missing = HashMap::new();
        assert!(template.format(&missing).is_err());
        assert_eq!(template.render_count(), 3);

        template.reset_render_count();
        assert_eq!(template.render_count(), 0);
    }

    #[test]
    fn test_render_count_counts_strict_and_runnable_paths() {
        let template = PromptTemplate::new("{a} {b}");

        let mut vars = HashMap::new();
        vars.insert("a", "x");
        vars.insert("b", "y");
        template.format_strict(&vars).unwrap();
        assert_eq!(
            template.render_count(),
            1,
            "strict path must bump the counter"
        );

        let mut owned = HashMap::new();
        owned.insert("a".to_string(), "x".to_string());
        owned.insert("b".to_string(), "y".to_string());
        // Runnable::invoke via the trait method on PromptTemplate.
        use lc_core::runnables::Runnable;
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(template.invoke(owned, None)).unwrap();
        assert_eq!(
            template.render_count(),
            2,
            "runnable path must bump the counter"
        );
    }

    // ---- partial variables ----

    #[test]
    fn test_partial_prefills_variables_for_later_renders() {
        let template = PromptTemplate::new("{greeting}, {name}!").partial(HashMap::from([(
            "greeting".to_string(),
            "Good morning".to_string(),
        )]));

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        assert_eq!(template.format(&vars).unwrap(), "Good morning, Alice!");

        // A later explicit value still wins over the pre-filled one.
        let mut overridden = HashMap::new();
        overridden.insert("name", "Bob");
        overridden.insert("greeting", "Good evening");
        assert_eq!(template.format(&overridden).unwrap(), "Good evening, Bob!");
    }

    #[test]
    fn test_partial_does_not_mutate_the_original() {
        let original = PromptTemplate::new("{a} {b}");
        let _partial = original.partial(HashMap::from([("a".to_string(), "A".to_string())]));

        // The original still requires both variables.
        let mut only_b = HashMap::new();
        only_b.insert("b", "B");
        assert!(original.format(&only_b).is_err());
        assert!(original.partial_variables().is_empty());
    }

    #[test]
    fn test_partial_unfilled_variables_and_strict_render() {
        let template = PromptTemplate::new("{a} {b}")
            .partial(HashMap::from([("a".to_string(), "A".to_string())]));

        assert_eq!(template.variables(), ["a", "b"]);
        assert_eq!(template.unfilled_variables(), ["b"]);
        assert!(template.variable_diff(["b"]).is_empty());

        // strict rendering accepts exactly the remaining variable
        let mut vars = HashMap::new();
        vars.insert("b", "B");
        assert_eq!(template.format_strict(&vars).unwrap(), "A B");
    }

    // ---- optional Jinja renderer ----

    #[cfg(feature = "jinja")]
    #[test]
    fn test_jinja_renderer_renders_jinja_syntax() {
        let template = PromptTemplate::new("Hello, {{ name }}!").with_renderer(Renderer::Jinja);

        assert_eq!(template.renderer(), Renderer::Jinja);
        assert_eq!(template.variables(), ["name"]);

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        assert_eq!(template.format(&vars).unwrap(), "Hello, Alice!");
    }

    #[cfg(feature = "jinja")]
    #[test]
    fn test_jinja_renderer_honours_partial_variables() {
        let template = PromptTemplate::new("Hello, {{ name }}!")
            .with_renderer(Renderer::Jinja)
            .partial(HashMap::from([("name".to_string(), "Alice".to_string())]));

        assert_eq!(template.format(&HashMap::new()).unwrap(), "Hello, Alice!");
        assert!(template.unfilled_variables().is_empty());
    }

    #[cfg(feature = "jinja")]
    #[test]
    fn test_jinja_renderer_rejects_undefined_variables() {
        let template = PromptTemplate::new("Hello, {{ name }}!").with_renderer(Renderer::Jinja);

        assert!(matches!(
            template.format(&HashMap::new()).unwrap_err(),
            PromptsError::RenderError(_)
        ));
    }

    #[cfg(not(feature = "jinja"))]
    #[test]
    fn test_jinja_renderer_without_feature_fails_loudly() {
        let template = PromptTemplate::new("Hello, {{ name }}!").with_renderer(Renderer::Jinja);

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        assert!(matches!(
            template.format(&vars).unwrap_err(),
            PromptsError::RendererUnavailable("jinja")
        ));
    }

    #[test]
    fn test_template_cache_parses_once_and_shared_counter() {
        let cache = PromptTemplateCache::new();
        assert!(cache.is_empty());

        let a = cache.get_or_insert("你好，{name}！");
        let b = cache.get_or_insert("你好，{name}！");
        let c = cache.get_or_insert("另一个 {t}");

        assert_eq!(cache.len(), 2, "two distinct templates cached");
        // Same source -> same Arc (shared parsed segments + shared counter).
        assert!(
            Arc::ptr_eq(&a, &b),
            "get_or_insert must return the identical Arc"
        );
        assert!(!Arc::ptr_eq(&a, &c));

        let mut vars = HashMap::new();
        vars.insert("name", "Alice");
        a.format(&vars).unwrap();
        assert_eq!(b.render_count(), 1, "a and b share one render counter");

        cache.clear();
        assert!(cache.is_empty());
    }
}

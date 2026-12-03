//! Shared capability negotiation for provider request paths.
//!
//! `lc-core` owns the capability model and the decision logic; this module
//! provides the request-path plumbing every provider needs: resolve the
//! declaration, notify the observer, and apply the message-level fallbacks
//! (dropping images/audio) that are identical across providers.

use lc_core::language_models::{LLMResult, StreamChunk};
use lc_core::model_registry::{
    resolve_capabilities, Capability, CapabilityAction, CapabilityCheck, CapabilityDecision,
    CapabilityEnforcement, CapabilityEvent, CapabilityObserver, CapabilityPolicy,
    ModelCapabilities, ModelRegistry,
};
use lc_schema::{ContentPart, Message};
use std::pin::Pin;
use std::sync::Arc;

use futures_util::Stream;

/// Result of negotiating one request: the messages to send, plus the decision
/// that gates provider-specific fields.
#[derive(Debug)]
pub(crate) struct Prepared {
    pub(crate) messages: Vec<Message>,
    pub(crate) decision: Option<CapabilityDecision>,
}

impl Prepared {
    /// Whether the decision allows `field`; legacy requests (no declaration)
    /// allow everything.
    pub(crate) fn allows(&self, field: impl Fn(&CapabilityDecision) -> bool) -> bool {
        self.decision.as_ref().is_none_or(field)
    }

    /// Whether this call should actually stream.
    pub(crate) fn streaming(&self, requested: bool) -> bool {
        requested && self.allows(|decision| decision.stream)
    }
}

/// Shared request preparation: negotiate, apply message-level fallbacks, and
/// inject the schema when structured output degrades to prompt+parse.
pub(crate) fn prepare(
    gate: &CapabilityGate<'_>,
    messages: Vec<Message>,
    requested: Vec<Capability>,
    structured_schema: Option<&serde_json::Value>,
) -> Result<Prepared, String> {
    let decision = gate.resolve(&requested)?;
    let Some(decision) = decision else {
        return Ok(Prepared {
            messages,
            decision: None,
        });
    };

    let messages = if decision.include_vision {
        messages
    } else {
        strip_images(messages)
    };
    let messages = if decision.audio {
        messages
    } else {
        strip_audio(messages)
    };
    let messages = if decision.structured_prompt {
        let Some(schema) = structured_schema else {
            return Err(
                "structured_output PromptAndParse requires a schema on this request".to_string(),
            );
        };
        inject_schema_prompt(messages, schema)
    } else {
        messages
    };

    Ok(Prepared {
        messages,
        decision: Some(decision),
    })
}

/// Wraps a completed answer as a one-item stream for the streaming fallback.
pub(crate) fn single_chunk_stream<E>(
    result: LLMResult,
) -> Pin<Box<dyn Stream<Item = Result<StreamChunk, E>> + Send>>
where
    E: Send + 'static,
{
    let chunk = StreamChunk {
        text: result.content,
        thinking_content: result.thinking_content,
        token_usage: result.token_usage,
        tool_calls: result.tool_calls,
        finish_reason: result.finish_reason,
    };
    Box::pin(futures_util::stream::once(async move { Ok(chunk) }))
}

fn inject_schema_prompt(mut messages: Vec<Message>, schema: &serde_json::Value) -> Vec<Message> {
    messages.insert(
        0,
        Message::system(format!(
            "Return ONLY valid JSON matching this schema, with no markdown fences \
             or explanation:\n{schema}"
        )),
    );
    messages
}

/// Everything a provider needs to negotiate one request.
pub(crate) struct CapabilityGate<'a> {
    pub(crate) provider: &'a str,
    pub(crate) model: &'a str,
    pub(crate) capabilities: Option<ModelCapabilities>,
    pub(crate) enforcement: CapabilityEnforcement,
    pub(crate) policy: &'a CapabilityPolicy,
    pub(crate) observer: Option<&'a Arc<dyn CapabilityObserver>>,
}

impl CapabilityGate<'_> {
    /// Resolves `requested`, returning `None` when the request must keep the
    /// legacy behavior (no declaration, or enforcement is off).
    pub(crate) fn resolve(
        &self,
        requested: &[Capability],
    ) -> Result<Option<CapabilityDecision>, String> {
        match self.enforcement {
            CapabilityEnforcement::Off => return Ok(None),
            CapabilityEnforcement::WhenDeclared if self.capabilities.is_none() => return Ok(None),
            CapabilityEnforcement::Strict if self.capabilities.is_none() => {
                return Err(
                    "capability_enforcement=Strict requires declared capabilities".to_string(),
                );
            }
            _ => {}
        }

        let capabilities = self
            .capabilities
            .expect("capabilities present after enforcement checks");
        let check = CapabilityCheck {
            declared: true,
            capabilities,
            missing: requested
                .iter()
                .copied()
                .filter(|capability| !capabilities.supports(*capability))
                .collect(),
        };

        let decision =
            match resolve_capabilities(self.provider, self.model, &check, requested, self.policy) {
                Ok(decision) => decision,
                Err(error) => {
                    self.notify(requested, &check.missing, error.actions());
                    return Err(error.to_string());
                }
            };

        self.notify(requested, &check.missing, &decision.actions);
        for note in &decision.notes {
            log::info!(
                target: "lc_providers::capability",
                "{}: {note}", self.model
            );
        }
        Ok(Some(decision))
    }

    fn notify(
        &self,
        requested: &[Capability],
        missing: &[Capability],
        actions: &[CapabilityAction],
    ) {
        if let Some(observer) = self.observer {
            observer.on_capability_decision(&CapabilityEvent {
                provider: self.provider.to_string(),
                model: self.model.to_string(),
                requested: requested.to_vec(),
                missing: missing.to_vec(),
                actions: actions.to_vec(),
            });
        }
    }
}

/// Capabilities declared by a registry for one model, if it knows the model or
/// its provider. Unknown models return `None` (never "supports everything").
pub(crate) fn registry_capabilities(
    registry: &ModelRegistry,
    provider: &str,
    model: &str,
) -> Option<ModelCapabilities> {
    let check = registry.check(provider, model, &[]);
    check.declared.then_some(check.capabilities)
}

/// Whether a declared model has opted into the JSON tool protocol.
///
/// True only when tools are declared unsupported **and** the policy degrades
/// them to JSON mode; this is the signal an agent uses to switch protocols.
pub(crate) fn uses_json_tool_protocol(
    capabilities: Option<ModelCapabilities>,
    enforcement: CapabilityEnforcement,
    policy: &CapabilityPolicy,
) -> bool {
    if enforcement == CapabilityEnforcement::Off {
        return false;
    }
    let Some(capabilities) = capabilities else {
        return false;
    };
    !capabilities.tools && policy.tools == lc_core::model_registry::ToolsFallback::JsonMode
}

pub(crate) fn message_has_image(message: &Message) -> bool {
    !message.images.is_empty()
        || message
            .content_parts
            .iter()
            .any(|part| matches!(part, ContentPart::Image { .. }))
}

pub(crate) fn message_has_audio(message: &Message) -> bool {
    !message.audio.is_empty()
        || message
            .content_parts
            .iter()
            .any(|part| matches!(part, ContentPart::Audio { .. }))
}

/// Removes image attachments from every message.
pub(crate) fn strip_images(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        message.images.clear();
        message
            .content_parts
            .retain(|part| !matches!(part, ContentPart::Image { .. }));
    }
    messages
}

/// Removes audio attachments from every message.
pub(crate) fn strip_audio(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        message.audio.clear();
        message
            .content_parts
            .retain(|part| !matches!(part, ContentPart::Audio { .. }));
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::model_registry::{StructuredFallback, VisionFallback};

    fn gate<'a>(
        capabilities: Option<ModelCapabilities>,
        policy: &'a CapabilityPolicy,
    ) -> CapabilityGate<'a> {
        CapabilityGate {
            provider: "test",
            model: "model",
            capabilities,
            enforcement: CapabilityEnforcement::WhenDeclared,
            policy,
            observer: None,
        }
    }

    #[test]
    fn no_declaration_keeps_messages_untouched() {
        let policy = CapabilityPolicy::default();
        let message = Message::human("describe").with_image(lc_schema::ImageContent::from_url(
            "https://example.test/cat.png",
        ));

        let prepared = prepare(&gate(None, &policy), vec![message], Vec::new(), None).unwrap();

        assert!(prepared.decision.is_none());
        assert_eq!(prepared.messages[0].images.len(), 1);
        assert!(prepared.allows(|decision| decision.native_tools));
        assert!(prepared.streaming(true));
    }

    #[test]
    fn declared_vision_false_drops_images() {
        let policy = CapabilityPolicy {
            vision: VisionFallback::DropImages,
            ..CapabilityPolicy::default()
        };
        let message = Message::human("describe").with_image(lc_schema::ImageContent::from_url(
            "https://example.test/cat.png",
        ));

        let prepared = prepare(
            &gate(Some(ModelCapabilities::default()), &policy),
            vec![message],
            vec![Capability::Vision],
            None,
        )
        .unwrap();

        assert!(prepared.messages[0].images.is_empty());
        assert!(!prepared.allows(|decision| decision.include_vision));
    }

    #[test]
    fn structured_prompt_fallback_injects_the_schema() {
        let policy = CapabilityPolicy {
            structured_output: StructuredFallback::PromptAndParse,
            ..CapabilityPolicy::default()
        };
        let schema =
            serde_json::json!({"type": "object", "properties": {"value": {"type": "integer"}}});

        let prepared = prepare(
            &gate(Some(ModelCapabilities::default()), &policy),
            vec![Message::human("give me a value")],
            vec![Capability::StructuredOutput],
            Some(&schema),
        )
        .unwrap();

        assert!(!prepared.allows(|decision| decision.structured_output));
        assert!(prepared.messages[0].content.contains("value"));
        assert_eq!(
            prepared.messages[0].message_type,
            lc_schema::MessageType::System
        );
    }
}

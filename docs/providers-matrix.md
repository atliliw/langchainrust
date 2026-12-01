# Provider capability matrix

Generated from `lc-providers::capability_matrix_markdown()`. Do not edit by hand.

| Provider | stream | tools | structured | vision | cache | logprobs | reasoning | audio |
|---|---|---|---|---|---|---|---|---|
| `openai` | yes | yes | yes | yes | yes | yes | yes | yes |
| `azure` | yes | yes | yes | yes | yes | yes | yes | yes |
| `anthropic` | yes | yes | yes | yes | yes | no | yes | no |
| `gemini` | yes | yes | yes | yes | no | no | yes | yes |
| `vertex` | yes | yes | yes | yes | no | no | yes | yes |
| `deepseek` | yes | yes | yes | no | no | no | yes | no |
| `qwen` | yes | yes | yes | yes | no | no | yes | no |
| `moonshot` | yes | yes | yes | yes | no | no | yes | no |
| `zhipu` | yes | yes | yes | yes | no | no | yes | no |
| `mistral` | yes | yes | yes | yes | no | no | no | no |
| `cohere` | yes | yes | yes | no | no | no | yes | no |
| `bedrock` | yes | yes | yes | yes | no | no | yes | no |
| `ollama` | yes | yes | no | yes | no | no | yes | no |
| `groq` | yes | yes | yes | no | no | no | yes | no |
| `openrouter` | yes | yes | yes | yes | no | no | yes | no |
| `xai` | yes | yes | yes | yes | no | no | yes | no |
| `together` | yes | yes | yes | yes | no | no | no | no |
| `fireworks` | yes | yes | yes | yes | no | no | no | no |
| `huggingface` | yes | yes | no | no | no | no | no | no |
| `llama-cpp` | yes | no | no | no | no | no | no | no |
| `openai-compatible` | yes | yes | yes | yes | no | no | no | no |

Model entries override provider defaults. Unknown providers are reported as
undeclared by `ModelRegistry::check` and are never assumed to support a
capability. `json_mode` is tracked separately on `ModelCapabilities` and is
not shown here because it is an output-format flag rather than a modality.

# Choose a teacher model

Omni AGI Studio can list models from configured OpenAI, Anthropic, Gemini, OpenRouter, and local Ollama connections.

## Use the model picker

1. Select the provider in the API teacher settings.
2. Save its API key, or configure the local Ollama endpoint.
3. Choose **Choose from provider models**.
4. Select an ID from the returned list, or enter an exact ID manually.

Listing models does not start a learning job. Start the teacher request after reviewing the selected model and material. A provider may charge for teacher requests.

A listed model may still be unavailable for your account or chosen operation. For a persistent list that you can edit or use offline, open [Saved model catalog](model-catalog.md).

## Connection reference

The current discovery implementation uses these endpoints:

| Provider | Listing endpoint |
| --- | --- |
| OpenAI | `https://api.openai.com/v1/models` |
| Anthropic | `https://api.anthropic.com/v1/models` |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/models` |
| OpenRouter | `https://openrouter.ai/api/v1/models/user` |
| Ollama | `/api/tags` on the configured loopback server |

Hosted providers use the installation's saved credential. Ollama lists models available to the local server. Provider-returned order is preserved; Gemini's `baseModelId` supplies the selectable ID.

## Results and cancellation

Results contain model IDs and provider metadata. `generationCompatibilityVerified: false` means discovery has not tested a model's ability to handle a teacher request.

Stop cancels the matching discovery request. Switching providers or changing credentials retires its pending result. Listing failures leave the manual model field available.

Responses are bounded to 2 MiB per page and 8 MiB in total. Exceeding that budget reports a discovery error rather than a partial list marked complete. Credentials and authorization headers are excluded from results.

[Learning guide](../TRAINING.md) · [Connections and tools](INTEGRATIONS.md)

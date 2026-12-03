# Choose a teacher model

In **Teacher learning**, choose the connection that will answer your learning
questions. A teacher supplies material for your Omni brain; selecting one does
not replace the brain with that model.

## Use the model picker

1. Select a **Provider**. For a local or custom server, enter its **API base URL**;
   store a key if that connection requires one. Local servers use loopback;
   custom remote APIs require public HTTPS.
2. A configured connection that supports discovery loads its model list. Choose
   **Choose from provider models** to filter the results, or **Refresh model
   list** to ask the connection again.
3. Select an ID, enter an exact ID manually or choose one from the
   [saved model catalog](model-catalog.md). Z.ai (GLM) uses a manual or saved ID.

Listing models does not start a learning job, download a model or check that it
can produce the requested media. Review the model and questions before choosing
**Learn from teacher**. Hosted teacher requests may incur charges.

## Connection reference

| Teacher connection | Where model choices come from |
| --- | --- |
| OpenAI, Anthropic, Gemini, OpenRouter, OpenUncensored | The provider's model list for the configured account. |
| Z.ai (GLM) | Enter the ID supplied by the provider; Studio does not fetch a model list. |
| Ollama | Installed models reported by the configured loopback server. Entries identified as cloud models are excluded from local choices. |
| MLX LM, LM Studio, oMLX, TensorFold, PrismML/Bonsai, BitNet, llama.cpp, vLLM, LocalAI, SGLang and other compatible local servers | Models reported by the server you already run. Use its base URL, not the full `/models` or `/chat/completions` route. |
| Custom HTTPS compatible API | Models returned by the configured public endpoint. Any saved key for it is scoped to that address. |

Groq and installed helper CLIs are separate [model connections](agents-and-model-connections.md), not API teachers. A **Local GGUF teacher** uses a selected file and runtime rather than a provider model list.

## Results and cancellation

**Stop model discovery** stops the list request, not an active learning job.
Changing the provider or credentials discards the old request's pending result.
If a list is empty, too large or unavailable, check the connection and enter a
known model ID or select a saved one. A listed or saved ID does not guarantee
that the account can use it for the selected operation.

[Learning guide](../TRAINING.md) · [Connections and tools](INTEGRATIONS.md)

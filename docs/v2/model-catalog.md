# Saved model catalog

Omni AGI Studio lets you keep a list of model IDs for optional API teachers, assistants, and reviewers. Use it when you want a familiar model or when a provider's live model list is unavailable.

## Choose a model

1. Open the teacher, assistant, or reviewer settings.
2. Select the provider and configure its connection.
3. Open **Choose from provider models** if the connection returned a live list, or open **Saved model catalog**.
4. Search the list and choose an ID.

You can also enter an exact model ID manually. Choosing an ID fills the model field; sending a request or starting a learning job is a separate action.

A saved ID is a reference, not a downloaded model or a guarantee of current access. Availability depends on the provider, account, endpoint, and requested media.

## Maintain saved IDs

Open **Maintain saved IDs** to add an ID and optional label, edit an entry, or remove one. Removing an entry only removes it from this catalog. A later live discovery may find it again.

Successful complete provider discovery can retain IDs and their source information. Saved entries show when and where they were observed. They remain available even if a subsequent provider list omits them.

Each catalog belongs to its provider and, for configurable servers, the exact
endpoint. IDs saved under the top-bar **Models** connection are app-wide, with
separate lists for the assistant and reviewer. A brain's own advice catalog
stays with that brain and channel. The teacher catalog is separate from both.
Saving an ID does not turn on a teacher, assistant or reviewer for a brain.

## Import and export a catalog

Choose **Import / export saved catalog** to save JSON, load a file, or paste a catalog. Review it and choose whether to merge or replace the destination list.

The destination provider and endpoint must match. Catalog files contain IDs, labels, and observation history. Credentials, model weights, and account access are configured separately.

Catalog maintenance is local. It does not need an API key; requesting a live provider list uses the configured connection.

## Troubleshooting

- **An ID is listed but a request fails:** check the account's access, model spelling, endpoint, supported media, and provider error.
- **Discovery is unavailable:** enter an exact ID or use a saved entry.
- **A local model is missing:** check that the local server is running and has the model installed. The catalog does not download it.
- **An edit reports a stale revision:** reload the catalog before applying the edit again.
- **An import is too large:** split the catalog. Imports and exports are limited to 16 MiB, with saved entries limited to 12 MiB per scope and 48 MiB per installation.

[Connections and tools](INTEGRATIONS.md) · [Provider discovery reference](api-teacher-model-discovery.md)

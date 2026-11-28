const byId = id => document.getElementById(id);
const previewBytes = 64 * 1024 * 1024;
const suffixes = new Map([
  ["image/png", ".png"], ["image/jpeg", ".jpg"], ["image/webp", ".webp"], ["image/gif", ".gif"],
  ["audio/wav", ".wav"], ["audio/wave", ".wav"], ["audio/x-wav", ".wav"], ["audio/mpeg", ".mp3"],
  ["audio/mp4", ".m4a"], ["audio/ogg", ".ogg"], ["audio/opus", ".opus"], ["audio/flac", ".flac"],
  ["audio/webm", ".weba"], ["audio/aac", ".aac"], ["video/mp4", ".mp4"], ["video/webm", ".webm"],
  ["video/quicktime", ".mov"], ["video/x-matroska", ".mkv"]
]);

export function createCompanionGallery({ call, selectedBrain, available }) {
  let ticket, cursor, previewUrl;
  const status = label => { byId("gallery-status").textContent = label; };
  const route = id => `/v1/brains/${encodeURIComponent(id)}/generated-media`;
  function clearPreview() {
    byId("gallery-preview").replaceChildren();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = undefined;
  }

  function refresh() {
    byId("review-gallery").disabled = !!ticket || !available();
    byId("next-gallery").disabled = !!ticket || !available();
    byId("next-gallery").hidden = !cursor;
  }

  function reset() {
    ticket?.controller.abort(); ticket = undefined;
    cursor = undefined; clearPreview();
    byId("gallery-rows").replaceChildren(); status(""); refresh();
  }

  async function run(work, expectedBrain) {
    const id = selectedBrain();
    if (ticket || !id || !available() || expectedBrain && id !== expectedBrain) return;
    const current = { id, controller: new AbortController() };
    ticket = current; refresh();
    const owns = () => ticket === current && selectedBrain() === id && available();
    try { await work(current, owns); }
    catch (error) { if (owns()) status(error instanceof Error ? error.message : "Could not open saved media."); }
    finally { if (ticket === current) { ticket = undefined; refresh(); } }
  }

  async function getBytes(current, row) {
    const response = await call(route(current.id) + "/" + encodeURIComponent(row.playbackId), { signal: current.controller.signal });
    if (response.headers.get("content-type") !== row.mimeType || Number(response.headers.get("content-length")) !== row.bytes) {
      await response.body?.cancel(); throw new Error("Studio did not return the selected file.");
    }
    return response;
  }

  async function preview(current, row, owns) {
    if (row.bytes > previewBytes) throw new Error("This file is too large for an in-browser preview. Use Save media.");
    const response = await getBytes(current, row), blob = await response.blob();
    if (blob.size !== row.bytes) throw new Error("Studio did not return every byte of this file.");
    if (!owns()) return;
    clearPreview();
    previewUrl = URL.createObjectURL(blob);
    const element = document.createElement(row.modality === "image" ? "img" : row.modality);
    if (row.modality === "image") element.alt = "Saved generated image";
    else { element.controls = true; element.preload = "metadata"; }
    element.src = previewUrl; byId("gallery-preview").append(element);
    status("Opened the selected saved media.");
  }

  async function save(current, row, owns) {
    const name = `studio-${row.modality}${suffixes.get(row.mimeType) ?? ".bin"}`;
    if (typeof window.showSaveFilePicker === "function") {
      const chosen = await window.showSaveFilePicker({ suggestedName: name });
      if (!owns()) return;
      const file = await chosen.createWritable();
      try {
        const response = await getBytes(current, row);
        if (!response.body) throw new Error("Studio did not open a file stream.");
        let bytes = 0;
        await response.body.pipeTo(new WritableStream({
          write(chunk) {
            bytes += chunk.byteLength;
            if (bytes > row.bytes || !owns()) throw new Error("The saved-media stream changed.");
            return file.write(chunk);
          }
        }));
        if (bytes !== row.bytes || !owns()) throw new Error("Studio did not return every byte of this file.");
        await file.close(); status("Media saved.");
      } catch (error) { await file.abort().catch(() => undefined); throw error; }
      return;
    }
    if (row.bytes > previewBytes) throw new Error("Use Studio or a browser with streaming Save As for this file.");
    const blob = await (await getBytes(current, row)).blob();
    if (blob.size !== row.bytes) throw new Error("Studio did not return the full file.");
    if (!owns()) return;
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = name; document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status("Download requested.");
  }

  async function list(current, owns, next) {
    const path = route(current.id) + (next && cursor ? "?cursor=" + encodeURIComponent(cursor) : "");
    const data = await (await call(path, { signal: current.controller.signal })).json();
    if (!owns()) return;
    if (data.brainId !== current.id || !Array.isArray(data.artifacts)) throw new Error("The host did not return this brain’s saved media.");
    cursor = data.nextCursor;
    const rows = data.artifacts.map(row => {
      const item = document.createElement("li");
      const when = new Date(row.createdAt);
      item.append(document.createTextNode(`${row.modality} · ${Number.isNaN(when.getTime()) ? "Saved" : when.toLocaleString()}${row.available ? "" : " · unavailable"} `));
      if (row.available && row.playbackId && suffixes.has(row.mimeType) && row.mimeType.startsWith(row.modality + "/")) {
        for (const [title, action] of [[`Preview ${row.modality}`, preview], ["Save media", save]]) {
          const button = document.createElement("button");
          button.type = "button"; button.textContent = title;
          button.onclick = () => { void run((owner, ownsFrame) => action(owner, row, ownsFrame), current.id); };
          item.append(button);
        }
      }
      return item;
    });
    byId("gallery-rows").replaceChildren(...rows);
    status(rows.length ? "Saved generated media loaded from Studio." : "No saved generated media on this brain.");
  }

  byId("review-gallery").onclick = () => { void run((owner, owns) => list(owner, owns, false)); };
  byId("next-gallery").onclick = () => { void run((owner, owns) => list(owner, owns, true)); };
  return { refresh, reset };
}

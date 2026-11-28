import { expect, it } from "vitest";
import { checkedConnectedMiniStockMediaCoverage, connectedMiniFileProfile, isConnectedMiniMediaName } from "../src/main/miniConnectedFileEncode";

it("routes stock media without changing WAV/GIF transactions and requires complete decoded coverage", () => {
  expect(connectedMiniFileProfile("audio", "source.mp3").traceSuffix).toBe("stock-audio-v1");
  expect(connectedMiniFileProfile("video", "source.mp4").traceSuffix).toBe("stock-video-v1");
  expect(connectedMiniFileProfile("audio", "source.wav").traceSuffix).toBe("pcm-wav-v1");
  expect(connectedMiniFileProfile("video", "source.gif").traceSuffix).toBe("animated-gif-v1");
  expect(isConnectedMiniMediaName("audio", "source.mp4")).toBe(false);
  const audio = { profile: "stock-audio-v1", sourceBytes: 128, decoderEof: true,
    sampleRate: 16_000, processedSamples: 1001, windowSize: 1000, windows: 2, tailSamples: 1 };
  expect(checkedConnectedMiniStockMediaCoverage("audio", audio, 128, 1000).units).toBe(1001);
  expect(() => checkedConnectedMiniStockMediaCoverage("audio", { ...audio, decoderEof: false }, 128, 1000)).toThrow();
  const video = { profile: "stock-video-v1", sourceBytes: 256, decoderEof: true,
    processedFrames: 7, windowSize: 4, windows: 2, tailFrames: 3 };
  expect(checkedConnectedMiniStockMediaCoverage("video", video, 256, 4).tail).toBe(3);
  expect(() => checkedConnectedMiniStockMediaCoverage("video", { ...video, tailFrames: 4 }, 256, 4)).toThrow();
});

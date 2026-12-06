import { describe, expect, it } from "vitest";
import { describeEvent, freshState, reduce, type RunState } from "./store";
import type { WspEvent } from "./types";

const ev = (seq: number, type: string, data: Record<string, unknown>): WspEvent => ({
  seq,
  ts: seq / 10,
  type,
  data,
});

function feed(state: RunState, events: WspEvent[]): RunState {
  return reduce(state, { type: "batch", events });
}

describe("run-state reducer", () => {
  it("accumulates the pipeline arc", () => {
    let s = freshState();
    s = feed(s, [
      ev(1, "model_loaded", {
        model_id: "tiny", num_layers: 6, hidden_size: 64, params: 1e6,
        vocab_size: 256, tensors: { "self_attn.o_proj": [64, 64] },
      }),
      ev(2, "run_status", { stage: "diagnose", message: "x", done: 1, total: 4 }),
      ev(3, "diagnose", {
        phase: "done", loop_rate: 1.0, accuracy: 0,
        dir_norms: { residual: [1, 2, 3, 4, 5, 6] },
      }),
      ev(4, "causal_probe", {
        idx: 0, total: 3, tensor: "self_attn.o_proj", layer: 4,
        columns: [3], corr_score: 0.5, d_fail: 1.0,
      }),
      ev(5, "trial_end", {
        trial: 0, params: {}, layers: [4], n_columns: 4,
        loop_proxy: 0.8, kl: 0.01, score: {},
      }),
      ev(6, "weights_delta", {
        reason: "trial", trial: 0,
        edits: [{
          layer: 4, tensor: "self_attn.o_proj", shape: [64, 64],
          columns: [3], col_norms: [0.5],
          heat_rows: 2, heat_cols: 2, heat_max: 0.5, heatmap: [0, .5, .5, 0],
        }],
      }),
    ]);
    expect(s.model?.num_layers).toBe(6);
    expect(s.stage).toBe("diagnose");
    expect(s.diag.done?.loop_rate).toBe(1.0);
    expect(s.probes).toHaveLength(1);
    expect(s.probeHit.has(4)).toBe(true);
    expect(s.trials[0].pareto).toBe(true);
    expect(s.cols.get("4:3")?.norm).toBe(0.5);
    expect(s.heatmaps.has("4:self_attn.o_proj")).toBe(true);
    expect(s.v).toBeGreaterThan(0);
  });

  it("revert kills live columns but keeps committed ones", () => {
    let s = freshState();
    s = feed(s, [
      ev(1, "weights_delta", {
        reason: "trial", trial: 0,
        edits: [{ layer: 2, tensor: "mlp.down_proj", shape: [4, 4],
                  columns: [1], col_norms: [0.3],
                  heat_rows: 1, heat_cols: 1, heat_max: .3, heatmap: [.3] }],
      }),
      ev(2, "revert", { reason: "trial", layers: [2], tensor: "mlp.down_proj" }),
      ev(3, "weights_delta", {
        reason: "commit", trial: null,
        edits: [{ layer: 3, tensor: "mlp.down_proj", shape: [4, 4],
                  columns: [7], col_norms: [0.4],
                  heat_rows: 1, heat_cols: 1, heat_max: .4, heatmap: [.4] }],
      }),
      ev(4, "revert", { reason: "reset", layers: [3], tensor: "mlp.down_proj" }),
    ]);
    expect(s.cols.get("2:1")?.live).toBe(false);
    expect(s.cols.get("3:7")?.live).toBe(true); // committed survives revert
  });

  it("replay restart wipes derived state", () => {
    let s = freshState();
    s = feed(s, [
      ev(1, "model_loaded", { model_id: "t", num_layers: 2, hidden_size: 8,
                              params: 1, vocab_size: 8, tensors: {} }),
      ev(2, "run_status", { stage: "replay", message: "restarting replay" }),
    ]);
    expect(s.model).toBeNull();
    expect(s.stage).toBe("replay");
  });

  it("describeEvent produces ticker text", () => {
    expect(
      describeEvent(ev(1, "trial_end", {
        trial: 3, params: {}, layers: [], n_columns: 2,
        loop_proxy: 0.5, kl: 0.001, score: {},
      }))
    ).toContain("trial 3");
    expect(describeEvent(ev(2, "sample_output", { phase: "token" }))).toBe("");
  });
});

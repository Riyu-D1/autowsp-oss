import type { TaskpackReportOutput, TaskpackStatusOutput } from "../types";

export const demoTaskpackStatus: TaskpackStatusOutput = {
  run_id: "edit_demo_static_site",
  status: "reported",
  rounds_run: 2,
  baseline_val: {
    "pass@1": 0.25,
    passed: 1,
    n: 4,
    ci95: [0.01, 0.7],
  },
  distilled_val: {
    "pass@1": 0.75,
    passed: 3,
    n: 4,
    ci95: [0.3, 0.99],
  },
  edit_manifest: {
    type: "low_rank_sft_hooks",
    rank: 4,
    tensors: [
      "model.layers.8.self_attn.o_proj",
      "model.layers.8.mlp.down_proj",
      "model.layers.9.self_attn.o_proj",
      "model.layers.9.mlp.down_proj",
    ],
    delta_fro_sum: 3.8421,
  },
};

export const demoTaskpackReport: TaskpackReportOutput = {
  run_id: "edit_demo_static_site",
  pack_name: "static-site-demo",
  model: "tiny-local-student",
  before: {
    "pass@1": 0.375,
    passed: 3,
    n: 8,
    ci95: [0.09, 0.7],
  },
  after: {
    "pass@1": 0.75,
    passed: 6,
    n: 8,
    ci95: [0.35, 0.97],
  },
  paired_test: {
    gained: 3,
    lost: 0,
    mcnemar_p: 0.25,
  },
  edit_manifest: demoTaskpackStatus.edit_manifest,
  caveats: [
    "small held-out suite: confidence intervals are wide",
    "task-pack gains are narrow and may not transfer to other tasks or models",
    "this does not make a small open-weight model frontier-class",
    "the pack and local model files must not be edited between taskpack_edit and taskpack_report",
  ],
  cached: false,
};

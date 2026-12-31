/**
 * PURPOSE: Names of the five kinds of model.
 * WHY:     Every dataset has all five kinds for two questions: is it an attack, and which type is it?
 *          That makes 3 x 5 x 2 = 30 models.
 */
export const MODEL_KINDS = {
  fedlgbm_secagg_dp: {
    name: "Main model",
    purpose: "Federated, with privacy noise. Overview and Replay use it.",
  },
  fedlgbm_secagg: {
    name: "Without privacy noise",
    purpose: "Shows what the privacy noise costs.",
  },
  centralized_baseline: {
    name: "All data in one place",
    purpose: "Shows what is possible when data is shared.",
  },
  federated_iid: {
    name: "Soft voting, same mix",
    purpose: "Simpler federated way: each gateway trains its own model and they vote.",
  },
  federated_non_iid: {
    name: "Soft voting, different mix",
    purpose: "The same, when every gateway sees other attacks.",
  },
} as const;

export type ModelKind = keyof typeof MODEL_KINDS;

export function modelIdFor(dataset: string, task: "binary" | "multiclass", kind: ModelKind): string {
  return task === "binary" ? `${dataset}__${kind}` : `${dataset}__multiclass__${kind}`;
}

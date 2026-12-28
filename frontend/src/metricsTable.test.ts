import { describe, expect, it } from "vitest";
import { COLUMNS, bestPerColumn, formatValue, type ModelRow } from "./metricsTable";

const rows: ModelRow[] = [
  { model: "nn", label: "NN", values: { mae_K: 9, rmse_K: 12, rel_l2: 0.05, coverage_90: 0.5, inference_ms: 1 } },
  { model: "pinn", label: "PINN", values: { mae_K: 5, rmse_K: 7, rel_l2: 0.03, coverage_90: 0.97, inference_ms: 2 } },
  { model: "full", label: "Full", values: { mae_K: 3, rmse_K: 4, rel_l2: 0.02, coverage_90: 0.91, inference_ms: null } },
];

describe("bestPerColumn", () => {
  const best = bestPerColumn(rows, COLUMNS);
  it("picks the lowest error", () => expect(best.mae_K).toEqual(["full"]));
  it("picks coverage closest to 0.90, not the highest", () => expect(best.coverage_90).toEqual(["full"]));
  it("ignores null values", () => expect(best.inference_ms).toEqual(["nn"]));
  it("reports ties", () => {
    const tie = bestPerColumn([rows[0]!, { ...rows[0]!, model: "copy" }], COLUMNS);
    expect(tie.mae_K).toEqual(["nn", "copy"]);
  });
  it("returns an empty list when every value is missing", () => {
    expect(bestPerColumn([{ model: "x", label: "X", values: {} }], COLUMNS).mae_K).toEqual([]);
  });
});

describe("formatValue", () => {
  it("formats numbers", () => expect(formatValue(3.14159, 2)).toBe("3.14"));
  it("shows n/a for missing values", () => {
    expect(formatValue(null, 2)).toBe("n/a");
    expect(formatValue(undefined, 2)).toBe("n/a");
  });
});

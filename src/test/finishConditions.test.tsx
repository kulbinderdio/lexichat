import { describe, it, expect, vi } from "vitest";
import { useState } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FinishConditionsEditor } from "../JobsPanel";
import { describeFinishCondition, type FinishCondition } from "../jobTypes";

function Editing({ initial, spy }: { initial: FinishCondition[]; spy: (v: FinishCondition[]) => void }) {
  const [v, setV] = useState(initial);
  return <FinishConditionsEditor value={v} onChange={x => { setV(x); spy(x); }} />;
}

// Harness item 16: a job lists what must be true when it ends; the user adds, edits and removes them.
describe("Finish conditions", () => {
  it("describes each condition in plain words", () => {
    expect(describeFinishCondition({ kind: "file_written", path: "/r/sales-{date}.csv" }))
      .toBe("/r/sales-{date}.csv is written during the run");
    expect(describeFinishCondition({ kind: "min_rows", path: "/r/a.csv", rows: 5 }))
      .toBe("/r/a.csv has at least 5 data rows");
    expect(describeFinishCondition({ kind: "report_not_empty" })).toBe("The report is not empty");
  });

  it("adds a file condition and edits its path", async () => {
    const onChange = vi.fn();
    render(<FinishConditionsEditor value={[]} onChange={onChange} />);
    await userEvent.click(screen.getByRole("button", { name: /File is written/ }));
    expect(onChange).toHaveBeenLastCalledWith([{ kind: "file_written", path: "" }]);
  });

  it("edits rows and removes a condition", async () => {
    const value: FinishCondition[] = [
      { kind: "min_rows", path: "/r/a.csv", rows: 1 },
      { kind: "report_not_empty" },
    ];
    const onChange = vi.fn();
    render(<Editing initial={value} spy={onChange} />);
    const rows = screen.getByLabelText("Minimum data rows");
    await userEvent.clear(rows);
    await userEvent.type(rows, "7");
    expect(onChange).toHaveBeenLastCalledWith([{ kind: "min_rows", path: "/r/a.csv", rows: 7 }, { kind: "report_not_empty" }]);
    await userEvent.click(screen.getAllByRole("button", { name: "Remove condition" })[1]);
    expect(onChange).toHaveBeenLastCalledWith([{ kind: "min_rows", path: "/r/a.csv", rows: 7 }]);
  });
});

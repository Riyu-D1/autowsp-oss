import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";
import { LoopText } from "./LoopText";

describe("LoopText", () => {
  it("renders plain token text without loop markup", () => {
    const { container } = render(
      <LoopText gen={{ tokens: [{ text: "hello world", loop: false }], status: null, done: false }} />,
    );
    expect(container.textContent).toBe("hello world");
    expect(container.querySelector(".loop")).toBeNull();
  });

  it("marks loop-detected token spans", () => {
    const { container } = render(
      <LoopText gen={{ tokens: [{ text: "abc", loop: true }], status: null, done: false }} />,
    );
    expect(container.querySelector(".loop")).not.toBeNull();
    expect(container.textContent).toBe("abc");
  });

  it("renders a final status pill when done", () => {
    const { container } = render(
      <LoopText gen={{ tokens: [{ text: "abc", loop: false }], status: "pass", done: true }} />,
    );
    expect(container.querySelector(".gen-status")).not.toBeNull();
    expect(container.textContent).toContain("pass");
  });
});

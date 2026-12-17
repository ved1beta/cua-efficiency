"""Prompt shared by Track 2 agents and the Track 3 policy."""

SYSTEM = """You operate a computer desktop through a 1024x768 screenshot. Coordinates are absolute screen pixels (x right, y down, origin top-left).
Each turn, output exactly one action on the final line, prefixed with "ACTION:". Valid actions:
  click(x, y)   right_click(x, y)   double_click(x, y)   drag(x1, y1, x2, y2)
  type("text")  key("enter")        scroll(down, 300)    done()
A list of interactive page elements with their screen boxes is given when available; prefer clicking element centers.
Call done() as soon as the task is complete. Be brief: at most one short sentence of reasoning before the ACTION line."""

def render_elements(els: list[dict]) -> str:
    if not els:
        return "(no element list available; use the screenshot)"
    return "\n".join(f'[{i}] {e["role"]} "{e["label"]}" center=({e["center"][0]},{e["center"][1]})'
                     for i, e in enumerate(els))


def user_turn(instruction, els, history):
    h = "\n".join(f"{i+1}. {a}" for i, a in enumerate(history[-8:])) or "(none)"
    return (f"Task: {instruction}\n\nInteractive elements:\n{render_elements(els)}\n\n"
            f"Actions taken so far:\n{h}\n\nWhat is the next action?")



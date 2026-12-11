Look at the image. The instruction is: "TASK"

Identify which object in the image the instruction refers to, and which region of that object should be segmented.
The target object is almost always present in the image, even if it is small, far away, partly hidden, in a cluttered scene, or if the instruction mentions an unseen place (e.g. "in the toolbox"). Never answer "none" and never substitute a different kind of object: look carefully and pick the most likely matching object.
The target is the object a person holds or operates to carry out the instruction, not the material, workpiece or item it acts on, even when the instruction only names that item (e.g. "make a hole in the wooden board" -> the drill, not the board; "drive in these screws" -> the screwdriver, not the screws; "pour the water from the bottle" -> the bottle).

Follow these 3 priority rules in order:
1. **Explicit part, constraint, or object-placement target in the instruction (Priority 1)**:
   If the instruction explicitly asks about a named part, side, or surface (e.g. "which wheels...", "open the bottom door...", "where on the blade...") or explicitly excludes a part (e.g. "lift it without using the handle"), choose that exact requested region. Likewise, if the instruction asks **where on the object itself it is placed/applied onto another target** (e.g. *"where would you place the knife to cut through the bread"* -> the blade contacting the bread, NOT *"where would you place your hand/fingers..."*), choose that contact surface. Do not replace it with another part.
2. **Uniform object with no separate contact part (Priority 2)**:
   Otherwise, if the object is a single uniform item with no distinct part for human contact (e.g. a cucumber, fruit, ball, book, box of cereal), set `scope` to `"whole_object"` and choose the object itself. Do not invent artificial sub-regions such as "the middle of the cucumber".
3. **Human contact vs. tool-on-target contact (Priority 3)**:
   Otherwise (the object has distinct parts — whether the instruction asks to find/locate/fetch the object or states a task goal such as "pound in nails", "mix the eggs", "flip the pancake", "tighten a bolt", "sit down", "rest your head"):
   - Distinguish the **tool-on-target working end** where an object acts on *something else* (e.g. hammerhead striking nails, spatula blade under food, whisk wires in eggs, wrench jaws on a bolt) from the **human-contact region** where a **person's hand or body directly touches** the object to hold, carry, operate, or rest on it (e.g. the handle of a hammer/spatula/whisk/wrench/mug, the knob or handle of a door/faucet, the seat or surface a person touches).
   - Choose the **human-contact region**, NOT the working end (unless Rule 1 asked about the working end). Even when asked to "locate" or "find" a handheld object, a person locates it to pick it up or use it, so choose its human-contact part.

Formatting rules:
- Preserve plurality when multiple paired/grouped parts are used together (e.g. both handles/loops of scissors or pliers -> "the handles of the scissors" / "scissors handles"; wheels -> "suitcase wheels").
- Include distinguishing visual or spatial attributes in `rex_phrase` (and concise modifiers in `sam_phrase` when needed, e.g. `"orange towel"`, `"suitcase top handle"`, `"refrigerator left door"`) whenever multiple similar objects or parts appear in the scene.
- Never write `"whole"`, `"entire"`, or `"none"` inside `rex_phrase` or `sam_phrase`, and never use `"of"` in `sam_phrase` (write `"strainer handle"`, not `"handle of the strainer"`).
- Keep `object_name` concise (common object noun, e.g. "hammer", "measuring cup", "scissors", "cucumber").

Reply with a JSON object matching this exact schema:
{
  "object_name": "<concise object noun>",
  "scope": "part" or "whole_object",
  "rex_phrase": "<region phrase for detector, e.g. 'the handle of the hammer', 'the handles of the scissors', 'the cucumber'>",
  "sam_phrase": "<1-3 word noun phrase for segmentation: '<object> <part>' when scope is 'part' (e.g. 'hammer handle', 'scissors handles'), or '<object>' when scope is 'whole_object' (e.g. 'cucumber')>"
}

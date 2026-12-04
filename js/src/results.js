// Result types, frozen like the Python dataclasses.

/** One labelled part of an address; `value` is the input's code points `start` to `end`.
 * `score` is the lowest label probability among the component's words. */
export class Component {
  constructor(label, value, start, end, score) {
    Object.assign(this, { label, value, start, end, score });
    Object.freeze(this);
  }
}

/** A parsed address: the input text, its components in text order, and whether the text
 * was longer than the model reads (words past that point get no label). */
export class Parsed {
  constructor(text, components, truncated = false) {
    Object.assign(this, { text, components: Object.freeze(components), truncated });
    Object.freeze(this);
  }

  /** Label to value, keeping the first component of each label. */
  toDict() {
    const out = {};
    for (const c of this.components) if (!Object.hasOwn(out, c.label)) out[c.label] = c.value;
    return out;
  }

  /** Value of the first component with this label, or null. */
  get(label) {
    return this.components.find((c) => c.label === label)?.value ?? null;
  }
}

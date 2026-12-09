"""Numbered facts for one prediction: observations from the machine's own data + facts retrieved from the local knowledge graph.

Every fact has an id (O1.. for observations, K1.. for knowledge-graph facts) so that an explanation can cite it and
notebook 11 can check the citations. Only the machine's data up to the prediction time and statistics learned from the
factory's TRAINING period are used.
"""
import re

import numpy as np

SENS = ["volt", "rotate", "pressure", "vibration"]

SYSTEM = ("You are an assistant for maintenance engineers. Use ONLY the numbered information provided. "
          "Cite the numbers in square brackets, like [O2] or [K3], after each statement. "
          "If the information does not show which component will fail, answer unknown. "
          "Do not invent causes, parts, numbers or events that are not in the information.")


def observations(Xw, mu, sd, cfg, machine, time, prob, thr):
    """Facts read from the 24-hour window the model saw. Xw: (window, features) normalized; mu, sd: the factory's local statistics."""
    g = cfg["feature_groups"]
    raw_last = np.asarray(Xw[-1], dtype=float) * np.asarray(sd) + np.asarray(mu)
    return {"machine": int(machine), "time": str(time), "prob": float(prob), "thr": float(thr),
            "z": {s: float(np.asarray(Xw)[:, g["sensors"][i]].mean()) for i, s in enumerate(SENS)},
            "errors": {e: int(round(raw_last[g["errors"][i]])) for i, e in enumerate(cfg["err_ids"])},
            "since": {c: float(raw_last[g["maintenance"][i]]) for i, c in enumerate(cfg["comps"])},
            "age": float(raw_last[g["age"][0]])}


def observation_lines(o):
    zt = ", ".join(f"{s} {o['z'][s]:+.1f}" for s in SENS)
    et = ", ".join(f"{e} x{n}" for e, n in o["errors"].items() if n > 0) or "none"
    st = ", ".join(f"{c} {h:.0f} h" for c, h in o["since"].items())
    return [{"id": "O1", "kind": "observation", "component": None,
             "text": f"The failure-prediction model raised an alert for machine {o['machine']} at {o['time']}: estimated probability of a failure within 24 h is {o['prob']:.2f} (alert threshold {o['thr']:.2f})."},
            {"id": "O2", "kind": "observation", "component": None,
             "text": f"Mean sensor values over the last 24 h, relative to this factory's normal range, in standard deviations: {zt}."},
            {"id": "O3", "kind": "observation", "component": None, "text": f"Errors logged in the last 48 h (count): {et}."},
            {"id": "O4", "kind": "observation", "component": None, "text": f"Hours since each component was last replaced: {st}."},
            {"id": "O5", "kind": "observation", "component": None, "text": f"Machine age: {o['age']:.0f} years."}]


def kg_facts(G, o, z_abnormal=1.0, min_shift=0.5):
    """Facts retrieved from the factory's local knowledge graph that are relevant to this case."""
    facts = []
    for e, n in o["errors"].items():                                    # errors seen -> what they usually precede
        if n <= 0:
            continue
        for _, mode, d in G.out_edges(f"ErrorCode:{e}", data=True):
            if d["relation"] == "PRECEDES":
                comp = G.nodes[mode]["component"]
                facts.append(("error_precedes", comp,
                              f"In this factory, {e} was logged in the 48 h before {comp} failures in {100 * d['rate']:.0f}% of the {d['n_failures']} {comp} failures "
                              f"(about {d['lift']:.0f} times more often than in normal hours)."))
    for s in SENS:                                                      # abnormal sensors -> failure modes with a similar drift
        zs = o["z"][s]
        if abs(zs) < z_abnormal:
            continue
        for _, mode, d in G.out_edges(f"Sensor:{s}", data=True):
            if d["relation"] == "SYMPTOM_OF" and np.sign(d["mean_shift_z"]) == np.sign(zs) and abs(d["mean_shift_z"]) >= min_shift:
                comp = G.nodes[mode]["component"]
                facts.append(("sensor_symptom", comp,
                              f"A {'rise' if zs > 0 else 'drop'} in {s} like this is typical before {comp} failures in this factory "
                              f"(on average {d['mean_shift_z']:+.1f} standard deviations in the 24 h before {d['n_failures']} failures)."))
        for _, cond, d in G.out_edges(f"Sensor:{s}", data=True):
            if d["relation"] == "INDICATES":
                facts.append(("domain_knowledge", None, f"General engineering knowledge: {G.nodes[cond]['description']}."))
    for c, hours in o["since"].items():                                 # component history of this factory
        fm = G.nodes[f"FailureMode:{c}"]
        if fm["n_failures_train"] == 0:
            facts.append(("no_failures", c, f"No {c} failure has been recorded in this factory's history."))
        elif fm.get("median_age_at_failure_h"):
            facts.append(("component_age", c, f"{c} failures in this factory typically occur about {fm['median_age_at_failure_h']:.0f} h after the component was replaced "
                                              f"(based on {fm['n_failures_train']} failures); this machine's {c} was replaced {hours:.0f} h ago."))
    mentioned = sorted({comp for kind, comp, _ in facts if kind in ("error_precedes", "sensor_symptom")})
    for c in mentioned:                                                 # what fixed those failures before
        for _, _, d in G.out_edges(f"FailureMode:{c}", data=True):
            if d["relation"] == "REMEDIATED_BY":
                facts.append(("remediation", c, f"When {c} failed in this factory, it was resolved by replacing the component in {100 * d['rate']:.0f}% of the {d['n_failures']} cases."))
    return [{"id": f"K{i + 1}", "kind": k, "component": c, "text": t} for i, (k, c, t) in enumerate(facts)]


SYSTEM_FREE = ("You are an assistant for maintenance engineers. Use the numbered information provided together with your general knowledge "
               "of industrial equipment maintenance. Cite observation numbers like [O2] where you rely on them. "
               "Give your best assessment even if the information is incomplete.")


SYSTEM_FORCED = ("You are an assistant for maintenance engineers. Use the numbered information provided together with your general knowledge "
                 "of industrial equipment maintenance. Cite observation numbers like [O2] where you rely on them. "
                 "You must always choose exactly one component, even when the information is incomplete.")


def build_prompt(obs_lines, facts=None, allow_unknown=True):
    parts = ["Observations:"] + [f"{f['id']}: {f['text']}" for f in obs_lines]
    if facts:
        parts += ["", "Knowledge-graph facts:"] + [f"{f['id']}: {f['text']}" for f in facts]
    if allow_unknown:
        task = "Task: In 2-4 sentences explain why the alert was raised and which component is most likely to fail, then give one maintenance action."
        fmt = "COMPONENT: <comp1, comp2, comp3, comp4 or unknown>"
    else:
        task = ("Task: In 2-4 sentences explain why the alert was raised, choose the ONE component most likely to fail "
                "(you must pick one of comp1, comp2, comp3 or comp4, even if unsure), then give one maintenance action.")
        fmt = "COMPONENT: <comp1, comp2, comp3 or comp4>"
    parts += ["", task, "Answer in exactly this format:", fmt, "EXPLANATION: <text with citations>", "ACTION: <one sentence>"]
    return "\n".join(parts)


def parse_answer(text):
    comp = re.search(r"COMPONENT:\s*\**\s*(comp[1-4]|unknown)", text, re.I)
    expl = re.search(r"EXPLANATION:\s*(.*?)(?:\n\s*ACTION:|$)", text, re.S | re.I)
    act = re.search(r"ACTION:\s*(.*)", text, re.S | re.I)
    return {"component": comp.group(1).lower() if comp else None,
            "explanation": expl.group(1).strip() if expl else None,
            "action": act.group(1).strip() if act else None,
            "cited": sorted(set(re.findall(r"\[([OK]\d+)\]", text)))}

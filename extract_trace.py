import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("/root/rdagent_work/.env", override=False)
from rdagent.log.storage import FileStorage


def extract_log_dir(log_dir_str: str, out_dir_str: str):
    log_dir = Path(log_dir_str)
    out_dir = Path(out_dir_str)
    factors_dir = out_dir / "factors"
    factors_dir.mkdir(parents=True, exist_ok=True)

    loop_dirs = sorted(
        [d for d in log_dir.iterdir() if d.is_dir() and d.name.startswith("Loop_")],
        key=lambda p: int(p.name.split("_")[1]),
    )

    summary = {
        "log_dir": str(log_dir),
        "num_loops": len(loop_dirs),
        "loops": [],
    }

    all_factors = []
    for ldir in loop_dirs:
        lidx = int(ldir.name.split("_")[1])
        stage = "Stage1_PDF_Report" if lidx < 3 else "Stage2_Autonomous_Evolution"

        msgs_by_tag = {}
        for m in FileStorage(ldir).iter_msg():
            msgs_by_tag[m.tag] = m.content

        def find_tag(substr: str):
            matches = [v for k, v in msgs_by_tag.items() if k.endswith(substr)]
            return matches[-1] if matches else None

        hypo_obj = find_tag("hypothesis generation")
        tasks_obj = find_tag("experiment generation")
        coder_ws_list = find_tag("coder result")
        runner_exp = find_tag("runner result")
        fb_obj = find_tag("feedback")

        hypo_dict = None
        if hypo_obj is not None:
            hypo_dict = {
                "hypothesis": getattr(hypo_obj, "hypothesis", ""),
                "reason": getattr(hypo_obj, "reason", ""),
                "concise_observation": getattr(hypo_obj, "concise_observation", None),
                "concise_knowledge": getattr(hypo_obj, "concise_knowledge", None),
            }

        tasks_list = []
        if tasks_obj is not None:
            for t in tasks_obj:
                tasks_list.append({
                    "factor_name": getattr(t, "factor_name", ""),
                    "description": getattr(t, "factor_description", ""),
                    "formulation": getattr(t, "factor_formulation", ""),
                    "variables": getattr(t, "variables", {}),
                })

        codes_dict = {}
        ws_list = None
        if runner_exp is not None and getattr(runner_exp, "sub_workspace_list", None):
            ws_list = runner_exp.sub_workspace_list
        elif coder_ws_list is not None:
            ws_list = coder_ws_list

        if ws_list is not None:
            for idx_w, ws in enumerate(ws_list):
                if ws is None:
                    continue
                t_name = None
                if getattr(ws, "target_task", None) is not None:
                    t_name = getattr(ws.target_task, "factor_name", None)
                if not t_name and idx_w < len(tasks_list):
                    t_name = tasks_list[idx_w]["factor_name"]
                if not t_name:
                    t_name = f"FACTOR_L{lidx}_{idx_w}"

                fdict = getattr(ws, "file_dict", {}) or {}
                code_str = fdict.get("factor.py")
                if code_str:
                    codes_dict[t_name] = code_str
                    py_name = f"L{lidx}_{stage}_{t_name}.py"
                    (factors_dir / py_name).write_text(code_str, encoding="utf-8")
                    t_meta = next((x for x in tasks_list if x["factor_name"] == t_name), {})
                    all_factors.append({
                        "loop_idx": lidx,
                        "stage": stage,
                        "factor_name": t_name,
                        "py_file": py_name,
                        "description": t_meta.get("description", ""),
                        "formulation": t_meta.get("formulation", ""),
                        "decision": bool(getattr(fb_obj, "decision", False)) if fb_obj is not None else False,
                    })

        qlib_res = None
        if runner_exp is not None and getattr(runner_exp, "result", None) is not None:
            res = runner_exp.result
            if hasattr(res, "to_dict"):
                d = res.to_dict()
                if isinstance(d, dict) and len(d) == 1 and isinstance(next(iter(d.values())), dict):
                    d = next(iter(d.values()))
                qlib_res = {str(k): (float(v) if v is not None else None) for k, v in d.items()}

        fb_dict = None
        if fb_obj is not None:
            fb_dict = {
                "decision": bool(getattr(fb_obj, "decision", False)),
                "observations": getattr(fb_obj, "observations", ""),
                "hypothesis_evaluation": getattr(fb_obj, "hypothesis_evaluation", ""),
                "new_hypothesis": getattr(fb_obj, "new_hypothesis", ""),
                "reason": getattr(fb_obj, "reason", ""),
            }

        summary["loops"].append({
            "loop_idx": lidx,
            "stage": stage,
            "hypothesis": hypo_dict,
            "tasks": tasks_list,
            "codes": codes_dict,
            "qlib_result": qlib_res,
            "feedback": fb_dict,
        })

    (out_dir / "evolution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "factor_manifest.json").write_text(
        json.dumps(all_factors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Extracted {len(summary['loops'])} loops and {len(all_factors)} coded factors to {out_dir}")
    for lp in summary["loops"]:
        qr = lp["qlib_result"] or {}
        print(
            f"  Loop {lp['loop_idx']} ({lp['stage']}): tasks={[t['factor_name'] for t in lp['tasks']]} | "
            f"coded={list(lp['codes'].keys())} | "
            f"Qlib IC={qr.get('IC')}, RankIC={qr.get('Rank IC')}, AnnExCost={qr.get('1day.excess_return_with_cost.annualized_return')}, "
            f"IR_Cost={qr.get('1day.excess_return_with_cost.information_ratio')}, SOTA_Decision={lp['feedback']['decision'] if lp['feedback'] else None}"
        )


if __name__ == "__main__":
    import sys
    extract_log_dir(sys.argv[1], sys.argv[2])

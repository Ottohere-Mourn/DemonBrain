"""Portable deterministic T2/T3 geometry scorer facade."""
from types import SimpleNamespace
from eval.geometry_core.pillar_t import evaluate_submission
def score(bundle, response, result_dir=None):
    q=bundle["question"]; truth=bundle["ground_truth"]; mode=q["output_primitive"]
    from eval.geometry_core.protocol import parse, validate
    candidate=parse(response,mode,role="output") if isinstance(response,str) else validate(response,mode,role="output")
    inp=q["input_blocks"][0]["data"]
    if isinstance(inp,str): inp=parse(inp,q["input_blocks"][0]["primitive"],role="input",composite=True)
    ctx=SimpleNamespace(question=q,truth=truth,input_obj=inp,input_primitive=q["input_blocks"][0]["primitive"],
                        target_obj=truth["target"],target_primitive=mode,active_refs=[],static_ref=q.get("static_ref"),metrics={})
    score=evaluate_submission(ctx,candidate)
    return {"score":score,"metrics":ctx.metrics.get("last_eval",{}),"parse_valid":True,"hard_pass":score>=90}

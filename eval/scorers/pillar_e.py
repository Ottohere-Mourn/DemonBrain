"""Portable deterministic E1/E3/E4 geometry scorer facade."""
from eval.geometry_core.pillar_e import preservation_metrics, _denoise_metrics
def score(bundle, response, result_dir=None):
    q=bundle["question"]; truth=bundle["ground_truth"]; mode=q["output_primitive"]; code=q["category_code"][:2]
    from eval.geometry_core.protocol import parse, validate
    candidate=parse(response,mode,role="output") if isinstance(response,str) else validate(response,mode,role="output")
    target=truth["target"]; baseline=q["input_blocks"][0]["data"]
    if isinstance(baseline,str): baseline=parse(baseline,q["input_blocks"][0]["primitive"],role="input",composite=True)
    if code=="E4": return _denoise_metrics(candidate,target,baseline,mode)
    return preservation_metrics(candidate,baseline,target,mode,positive_progress_gate=(code=="E1"))

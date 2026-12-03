def compare(control_n, control_rto, treatment_n, treatment_rto, avoidable_cost, intervention_cost, additional_cost=0):
    """Illustrative ITT estimate; use mature, randomized eligible cohorts.
    Cost inputs must be incremental and avoid double-counting.
    """
    if min(control_n,treatment_n)<=0 or not (0<=control_rto<=control_n and 0<=treatment_rto<=treatment_n):
        raise ValueError("Invalid cohort counts")
    if min(avoidable_cost,intervention_cost,additional_cost)<0:
        raise ValueError("Invalid costs")
    c,t=control_rto/control_n,treatment_rto/treatment_n
    prevented=(c-t)*treatment_n
    return {"control_rate":c,"treatment_rate":t,"absolute_reduction_pp":100*(c-t),
        "relative_reduction":(c-t)/c if c else None,"estimated_incremental_prevented":prevented,
        "estimated_net_logistics_savings":prevented*avoidable_cost-intervention_cost-additional_cost}

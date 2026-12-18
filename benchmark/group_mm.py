import flag_blas

if flag_blas.device == "npu":
    from benchmark import group_mm_ascend as _group_mm_impl
elif flag_blas.vendor_name == "thead":
    from benchmark import group_mm_thead as _group_mm_impl
elif flag_blas.vendor_name == "iluvatar":
    from benchmark import group_mm_iluvatar as _group_mm_impl
else:
    _group_mm_impl = None


def group_mm(group_A, group_B, group_list, group_out):
    if _group_mm_impl is None:
        raise RuntimeError(
            f"No grouped GEMM hybrid route for vendor {flag_blas.vendor_name!r}"
        )
    return _group_mm_impl.group_mm(group_A, group_B, group_list, group_out)

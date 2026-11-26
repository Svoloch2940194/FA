#version 0 (start)
# 0.433-0.434 (0.433 on device 1)
# @triton.jit
# def _vdv_atn_fwd_inner(acc, l_i, m_i, q, #
#                     K_block_ptr, V_block_ptr, ATTEN_MASK, #BLOCK_M
#                     stride_am, start_m, qk_scale: tl.constexpr,  #
#                     BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,  #
#                     STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,  #
#                     N_CTX: tl.constexpr, fp8_v: tl.constexpr):
#     if STAGE == 1:
#         tl.static_assert(BLOCK_M >= BLOCK_N)
#         lo, hi = 0, start_m * BLOCK_M
#     elif STAGE == 2:
#         tl.static_assert(BLOCK_M >= BLOCK_N)
#         lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
#         lo = tl.multiple_of(lo, BLOCK_M)
#         attn_mask_ptr = tl.make_block_ptr(
#             base = ATTEN_MASK,
#             shape=(N_CTX, N_CTX),
#             strides=(stride_am, 1),
#             offsets=(start_m * BLOCK_M, lo),
#             block_shape=(BLOCK_M, BLOCK_N),
#             order=(1, 0)
#         )
#     else:
#         lo, hi = 0, N_CTX
        
#     K_block_ptr = tl.advance(K_block_ptr, (lo, 0))
#     V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
#     # loop over k, v and update accumulator
#     for start_n in tl.range(lo, hi, BLOCK_N): #, loop_unroll_factor=2):
#         start_n = tl.multiple_of(start_n, BLOCK_N)
#         # -- compute qk ----
#         k = tl.load(K_block_ptr)

      
#         trans_k = tl.trans(k)
#         qk = tl.dot(q, trans_k)
#         # ------------------------------

#         if STAGE == 2:
#             curr_mask_ptr = attn_mask_ptr
#             mask = tl.load(curr_mask_ptr)
#             qk = qk * qk_scale + tl.where(mask, -1.0e4, 0)
#             m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
#             qk -= m_ij[:, None]
#             attn_mask_ptr = tl.advance(attn_mask_ptr, (0, BLOCK_N))
#         else:
#             qk = qk * qk_scale
#             m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
#             qk = qk - m_ij[:, None]
#         p = tl.math.exp(qk)
#         p_cast = p.to(q.type)
#         v = tl.load(V_block_ptr)
#         pv = tl.dot(p_cast, v)
#         #pv = tl.dot(p, v)
#         l_ij = tl.sum(p, 1)
#         # -- update m_i and l_i
#         alpha = tl.math.exp(m_i - m_ij)
#         #alpha = tl.math.exp2(m_i - m_ij)
#         l_i = l_i * alpha + l_ij
#         # -- update output accumulator --
#         acc = acc * alpha[:, None] + pv

#         m_i = m_ij.to(m_i.type) 
#         V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
#         K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))
#     return acc, l_i, m_i



#version 1
# @triton.jit
# def _vdv_atn_fwd_inner(
#     acc, l_i, m_i, q,
#     K_block_ptr, V_block_ptr, ATTEN_MASK,
#     stride_am, start_m, qk_scale: tl.constexpr,
#     BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
#     STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
#     N_CTX: tl.constexpr, fp8_v: tl.constexpr
# ):
#     if STAGE == 1:
#         tl.static_assert(BLOCK_M >= BLOCK_N)
#         lo, hi = 0, start_m * BLOCK_M
#     elif STAGE == 2:
#         tl.static_assert(BLOCK_M >= BLOCK_N)
#         lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
#         lo = tl.multiple_of(lo, BLOCK_M)
#         attn_mask_ptr = tl.make_block_ptr(
#             base=ATTEN_MASK,
#             shape=(N_CTX, N_CTX),
#             strides=(stride_am, 1),
#             offsets=(start_m * BLOCK_M, lo),
#             block_shape=(BLOCK_M, BLOCK_N),
#             order=(1, 0)
#         )
#     else:
#         lo, hi = 0, N_CTX

#     K_block_ptr = tl.advance(K_block_ptr, (lo, 0))
#     V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

#     q_scaled = (q * qk_scale).to(q.type)

#     for start_n in tl.range(lo, hi, BLOCK_N):
#         start_n = tl.multiple_of(start_n, BLOCK_N)
        
#         k = tl.load(K_block_ptr)
#         qk = tl.dot(q_scaled, tl.trans(k))

#         if STAGE == 2:
#             mask = tl.load(attn_mask_ptr)
#             qk = qk + tl.where(mask, -1.0e4, 0.0)
#             attn_mask_ptr = tl.advance(attn_mask_ptr, (0, BLOCK_N))
#         m_ij = tl.maximum(m_i, tl.max(qk, 1))
#         qk = qk - m_ij[:, None]
#         qk = tl.math.exp(qk)
        
#         l_ij = tl.sum(qk, 1)
#         p_cast = qk.to(q.type)

#         v = tl.load(V_block_ptr)
#         pv = tl.dot(p_cast, v)

#         alpha = tl.math.exp(m_i - m_ij)
#         l_i = l_i * alpha + l_ij
#         acc = acc * alpha[:, None] + pv

#         m_i = m_ij
#         V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
#         K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))

#     return acc, l_i, m_i

#version 2
# @triton.jit
# def _vdv_atn_fwd_inner(
#     acc,
#     l_i,
#     m_i,
#     q,
#     K_block_ptr,
#     V_block_ptr,
#     ATTEN_MASK,
#     stride_am,
#     start_m,
#     qk_scale: tl.constexpr,
#     BLOCK_M: tl.constexpr,
#     HEAD_DIM: tl.constexpr,
#     BLOCK_N: tl.constexpr,
#     STAGE: tl.constexpr,
#     offs_m: tl.constexpr,
#     offs_n: tl.constexpr,
#     N_CTX: tl.constexpr,
#     fp8_v: tl.constexpr,
# ):
#   if STAGE == 1:
#     tl.static_assert(BLOCK_M >= BLOCK_N)
#     lo, hi = 0, start_m * BLOCK_M
#   elif STAGE == 2:
#     tl.static_assert(BLOCK_M >= BLOCK_N)
#     lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
#     lo = tl.multiple_of(lo, BLOCK_M)
#     attn_mask_ptr = tl.make_block_ptr(
#         base=ATTEN_MASK,
#         shape=(N_CTX, N_CTX),
#         strides=(stride_am, 1),
#         offsets=(start_m * BLOCK_M, lo),
#         block_shape=(BLOCK_M, BLOCK_N),
#         order=(1, 0),
#     )
#   else:
#     lo, hi = 0, N_CTX

#   K_block_ptr = tl.advance(K_block_ptr, (lo, 0))
#   V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

#   # Используем q.dtype вместо q.type для корректного каста на Ascend
#   q_scaled = (q * qk_scale).to(q.dtype)

#   for start_n in tl.range(lo, hi, BLOCK_N):
#     start_n = tl.multiple_of(start_n, BLOCK_N)

#     # 1. Вычисление Q * K^T на Cube Core
#     k = tl.load(K_block_ptr)
#     qk = tl.dot(q_scaled, tl.trans(k))

#     # 2. Применение маски (если диагональный блок при causal=True)
#     if STAGE == 2:
#       mask = tl.load(attn_mask_ptr)
#       qk = qk + tl.where(mask, -1.0e4, 0.0)
#       attn_mask_ptr = tl.advance(attn_mask_ptr, (0, BLOCK_N))

#     # 3. Online Softmax на Vector Core (переиспользуем qk для экономии UB)
#     m_ij = tl.maximum(m_i, tl.max(qk, 1))
#     qk = qk - m_ij[:, None]
#     qk = tl.math.exp(qk)
#     l_ij = tl.sum(qk, 1)

#     # 4. Умножение P * V на Cube Core
#     p_cast = qk.to(q.dtype)
#     v = tl.load(V_block_ptr)
#     pv = tl.dot(p_cast, v)

#     # 5. Обновление аккумулятора и статистик
#     alpha = tl.math.exp(m_i - m_ij)
#     l_i = l_i * alpha + l_ij
#     acc = acc * alpha[:, None] + pv
#     m_i = m_ij

#     # Сдвиг указателей на следующий блок
#     V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
#     K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))

#   return acc, l_i, m_i

#version 3
# @triton.jit
# def _vdv_atn_fwd_inner(
#     acc,
#     l_i,
#     m_i,
#     q,
#     K_block_ptr,
#     V_block_ptr,
#     ATTEN_MASK,
#     stride_am,
#     start_m,
#     qk_scale: tl.constexpr,
#     BLOCK_M: tl.constexpr,
#     HEAD_DIM: tl.constexpr,
#     BLOCK_N: tl.constexpr,
#     STAGE: tl.constexpr,
#     offs_m: tl.constexpr,
#     offs_n: tl.constexpr,
#     N_CTX: tl.constexpr,
#     fp8_v: tl.constexpr,
# ):
#   if STAGE == 1:
#     tl.static_assert(BLOCK_M >= BLOCK_N)
#     lo, hi = 0, start_m * BLOCK_M
#   elif STAGE == 2:
#     tl.static_assert(BLOCK_M >= BLOCK_N)
#     lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
#     lo = tl.multiple_of(lo, BLOCK_M)
#     attn_mask_ptr = tl.make_block_ptr(
#         base=ATTEN_MASK,
#         shape=(N_CTX, N_CTX),
#         strides=(stride_am, 1),
#         offsets=(start_m * BLOCK_M, lo),
#         block_shape=(BLOCK_M, BLOCK_N),
#         order=(1, 0),
#     )
#   else:
#     lo, hi = 0, N_CTX

#   K_block_ptr = tl.advance(K_block_ptr, (lo, 0))
#   V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

#   q_scaled = (q * qk_scale).to(q.dtype)

#   for start_n in tl.range(lo, hi, BLOCK_N):
#     start_n = tl.multiple_of(start_n, BLOCK_N)

#     k = tl.load(K_block_ptr)
#     v = tl.load(V_block_ptr)

#     qk = tl.dot(q_scaled, tl.trans(k))

#     if STAGE == 2:
#       mask = tl.load(attn_mask_ptr)
#       qk = tl.where(mask, -1.0e4, qk)
#       attn_mask_ptr = tl.advance(attn_mask_ptr, (0, BLOCK_N))

#     m_ij = tl.maximum(m_i, tl.max(qk, 1))
#     qk = tl.math.exp(qk - m_ij[:, None])
#     l_ij = tl.sum(qk, 1)
#     p_cast = qk.to(q.dtype)

#     pv = tl.dot(p_cast, v)

#     m_i = tl.math.exp(m_i - m_ij)
#     l_i = l_i * m_i + l_ij
#     acc = acc * m_i[:, None] + pv
#     m_i = m_ij

#     V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
#     K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))

#   return acc, l_i, m_i

# version 4
@triton.jit
def _vdv_atn_fwd_inner(
    acc, l_i, m_i, q,
    K_block_ptr, V_block_ptr, ATTEN_MASK,
    stride_am: tl.constexpr,
    task_m_idx,
    sm_scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m, offs_n,
    N_CTX: tl.constexpr,
    fp8_v: tl.constexpr,
):
    if STAGE == 1:
        lo, hi = 0, task_m_idx * BLOCK_M
    elif STAGE == 2:
        lo, hi = task_m_idx * BLOCK_M, (task_m_idx + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
    else:
        lo, hi = 0, N_CTX

    K_block_ptr = tl.advance(K_block_ptr, (lo, 0))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    RCP_LN2: tl.constexpr = 1.4426950408889634
    qk_scale: tl.constexpr = sm_scale * RCP_LN2

    if ATTEN_MASK is not None:
        am_ptrs = ATTEN_MASK + offs_m[:, None] * stride_am + (lo + offs_n[None, :])

    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)

        k = tl.load(K_block_ptr)
        qk = tl.dot(q, tl.trans(k))
        qk = qk * qk_scale

        if ATTEN_MASK is not None:
            atten_mask = tl.load(am_ptrs)
            qk += atten_mask * RCP_LN2
            am_ptrs += BLOCK_N

        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = tl.where(mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = tl.load(V_block_ptr)
        if fp8_v:
            p = p.to(tl.float8e5)
        else:
            p = p.to(v.dtype)

        acc += tl.dot(p, v)

        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))

    return acc, l_i, m_i

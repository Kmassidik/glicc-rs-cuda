import Base

# ==============================================================================
# glicc-rs-cuda Formal Verification Suite (S20) in Bend 2
# Maps 1-to-1 with TEST_SUITE.md Section S20 (S20.001 - S20.010)
# Static proof verification ONLY:
#   bend test.bend --check-only
#   bend test.bend --verdict
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Elementary Nat / Bool Proof Helpers
# ------------------------------------------------------------------------------

def bool_disc(b: Bool) -> Type:
  match b:
    case False{}:
      Unit
    case True{}:
      Empty

def absurd_empty(-A: Type, e: Empty) -> A:
  match e:

def absurd_false_eq_true(-A: Type, eq: {False{} == True{} : Bool}) -> A:
  absurd_empty(A, %eq : bool_disc(_); Unit{})

law nat_add_zero:
  for +a: Nat
  {Nat.add(a, 0n) == a : Nat}

def nat_add_zero(a):
  match a:
    case 0n:
      {==}
    case 1n+ap:
      %nat_add_zero(ap) : {1n+Nat.add(ap, 0n) == 1n+_ : Nat}
      {==}

law nat_add_succ_r:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}

def nat_add_succ_r(a, b):
  match a:
    case 0n:
      {==}
    case 1n+ap:
      %nat_add_succ_r(ap, b) : {1n+Nat.add(ap, 1n+b) == 1n+_ : Nat}
      {==}

law nat_add_comm:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, b) == Nat.add(b, a) : Nat}

def nat_add_comm(a, b):
  match a:
    case 0n:
      Equal.sym(Nat, Nat.add(b, 0n), b, nat_add_zero(b))
    case 1n+ap:
      s1s = Equal.sym(Nat, Nat.add(ap, b), Nat.add(b, ap), nat_add_comm(ap, b))
      s2 = nat_add_succ_r(b, ap)
      %s1s : {1n+_ == Nat.add(b, 1n+ap) : Nat}
      Equal.sym(Nat, Nat.add(b, 1n+ap), 1n+Nat.add(b, ap), s2)

law nat_sub_zero_r:
  for a: Nat
  {Nat.sub(a, 0n) == a : Nat}

def nat_sub_zero_r(a):
  match a:
    case 0n:
      {==}
    case 1n+ap:
      {==}

law nat_add_sub_cancel_r:
  for +pos: Nat
  for +drafted: Nat
  {Nat.sub(Nat.add(pos, drafted), drafted) == pos : Nat}

def nat_add_sub_cancel_r(pos, drafted):
  match drafted:
    case 0n:
      p1 = Equal.sym(Nat, Nat.add(pos, 0n), pos, nat_add_zero(pos))
      %p1 : {Nat.sub(_, 0n) == pos : Nat}
      nat_sub_zero_r(pos)
    case 1n+dp:
      step1 = Equal.sym(Nat, Nat.add(pos, 1n+dp), 1n+Nat.add(pos, dp), nat_add_succ_r(pos, dp))
      %step1 : {Nat.sub(_, 1n+dp) == pos : Nat}
      nat_add_sub_cancel_r(pos, dp)

law nat_le_refl:
  for a: Nat
  {Nat.is_le(a, a) == True{} : Bool}

def nat_le_refl(a):
  match a:
    case 0n:
      {==}
    case 1n+ap:
      nat_le_refl(ap)

law nat_le_trans:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for ab: {Nat.is_le(a, b) == True{} : Bool}
  for bc: {Nat.is_le(b, c) == True{} : Bool}
  {Nat.is_le(a, c) == True{} : Bool}

def nat_le_trans(a, b, c, ab, bc):
  match a b c:
    case 0n _ 0n:
      {==}
    case 0n _ 1n+cp:
      {==}
    case 1n+ap 0n _:
      absurd_false_eq_true({Nat.is_le(1n+ap, c) == True{} : Bool}, ab)
    case 1n+ap 1n+bp 0n:
      absurd_false_eq_true({Nat.is_le(1n+ap, 0n) == True{} : Bool}, bc)
    case 1n+ap 1n+bp 1n+cp:
      nat_le_trans(ap, bp, cp, ab, bc)

law nat_le_add_self_l:
  for +b: Nat
  for +c: Nat
  {Nat.is_le(c, Nat.add(b, c)) == True{} : Bool}

def nat_le_add_self_l(b, c):
  match b c:
    case 0n 0n:
      {==}
    case 1n+bp 0n:
      {==}
    case 0n 1n+cp:
      nat_le_refl(cp)
    case 1n+bp 1n+cp:
      step = Equal.sym(Nat, Nat.add(1n+bp, 1n+cp), 1n+Nat.add(1n+bp, cp), nat_add_succ_r(1n+bp, cp))
      %step : {Nat.is_le(1n+cp, _) == True{} : Bool}
      nat_le_add_self_l(1n+bp, cp)

law nat_le_add_r:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for ab: {Nat.is_le(a, b) == True{} : Bool}
  {Nat.is_le(Nat.add(a, c), Nat.add(b, c)) == True{} : Bool}

def nat_le_add_r(a, b, c, ab):
  match a b:
    case 0n _:
      nat_le_add_self_l(b, c)
    case 1n+ap 0n:
      absurd_false_eq_true({Nat.is_le(1n+Nat.add(ap, c), Nat.add(0n, c)) == True{} : Bool}, ab)
    case 1n+ap 1n+bp:
      nat_le_add_r(ap, bp, c, ab)

law nat_min_le_l:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(Nat.min(a, b), a) == True{} : Bool}

def nat_min_le_l(a, b):
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      nat_min_le_l(ap, bp)

law nat_min_le_r:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(Nat.min(a, b), b) == True{} : Bool}

def nat_min_le_r(a, b):
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      nat_min_le_r(ap, bp)

law nat_le_sub_add:
  for +r: Nat
  for +m: Nat
  for rm: {Nat.is_le(r, m) == True{} : Bool}
  {Nat.add(Nat.sub(m, r), r) == m : Nat}

def nat_le_sub_add(r, m, rm):
  match r m:
    case 0n _:
      e1 = Equal.sym(Nat, Nat.sub(m, 0n), m, nat_sub_zero_r(m))
      e2 = nat_add_zero(m)
      %e1 : {Nat.add(_, 0n) == m : Nat}
      e2
    case 1n+rp 0n:
      absurd_false_eq_true({Nat.add(Nat.sub(0n, 1n+rp), 1n+rp) == 0n : Nat}, rm)
    case 1n+rp 1n+mp:
      ih = nat_le_sub_add(rp, mp, rm)
      s1 = Equal.sym(Nat, Nat.add(Nat.sub(mp, rp), 1n+rp), 1n+Nat.add(Nat.sub(mp, rp), rp), nat_add_succ_r(Nat.sub(mp, rp), rp))
      %s1 : {_ == 1n+mp : Nat}
      %ih : {1n+Nat.add(Nat.sub(mp, rp), rp) == 1n+_ : Nat}
      {==}

law nat_add_le_cancel_left_component:
  for +a: Nat
  for +b: Nat
  for +m: Nat
  for le: {Nat.is_le(Nat.add(a, b), m) == True{} : Bool}
  {Nat.is_le(a, m) == True{} : Bool}

def nat_add_le_cancel_left_component(a, b, m, le):
  match a m:
    case 0n 0n:
      {==}
    case 0n 1n+mp:
      {==}
    case 1n+ap 0n:
      absurd_false_eq_true({Nat.is_le(1n+ap, 0n) == True{} : Bool}, le)
    case 1n+ap 1n+mp:
      nat_add_le_cancel_left_component(ap, b, mp, le)

law nat_is_eq_sound:
  for +a: Nat
  for +b: Nat
  for eq: {Nat.is_eq(a, b) == True{} : Bool}
  {a == b : Nat}

def nat_is_eq_sound(a, b, eq):
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      absurd_false_eq_true({0n == 1n+bp : Nat}, eq)
    case 1n+ap 0n:
      absurd_false_eq_true({1n+ap == 0n : Nat}, eq)
    case 1n+ap 1n+bp:
      ih = nat_is_eq_sound(ap, bp, eq)
      %ih : {1n+ap == 1n+_ : Nat}
      {==}

law nat_le_and_ne_implies_succ_le:
  for +r: Nat
  for +bp: Nat
  for le: {Nat.is_le(r, bp) == True{} : Bool}
  for ne: {Nat.is_eq(r, bp) == False{} : Bool}
  {Nat.is_le(1n+r, bp) == True{} : Bool}

def nat_le_and_ne_implies_succ_le(r, bp, le, ne):
  match r bp:
    case 0n 0n:
      absurd_false_eq_true({Nat.is_le(1n, 0n) == True{} : Bool}, Equal.sym(Bool, True{}, False{}, ne))
    case 0n 1n+bpp:
      match bpp:
        case 0n:
          {==}
        case 1n+_:
          {==}
    case 1n+rp 0n:
      absurd_false_eq_true({Nat.is_le(2n+rp, 0n) == True{} : Bool}, le)
    case 1n+rp 1n+bpp:
      nat_le_and_ne_implies_succ_le(rp, bpp, le, ne)

# ------------------------------------------------------------------------------
# 2. Engine Models (Context Budget, Chunking, Prefix Cache, MTP, Abort, KV)
# ------------------------------------------------------------------------------

def clamp_prompt(+n_prompt: Nat, +reserve: Nat, +max_ctx: Nat) -> Nat:
  Nat.min(n_prompt, Nat.sub(max_ctx, reserve))

def has_decode_budget(+n_prompt: Nat, +min_comp: Nat, +max_ctx: Nat) -> Bool:
  Nat.is_le(Nat.add(n_prompt, min_comp), max_ctx)

type ChunkState is Data:
  CS{chunks: Nat, rem: Nat}

def cs_chunks(cs: ChunkState) -> Nat:
  match cs:
    case CS{c, _}:
      c

def cs_rem(cs: ChunkState) -> Nat:
  match cs:
    case CS{_, r}:
      r

def chunk_branch(+bp: Nat, +c: Nat, +r: Nat, b: Bool) -> ChunkState:
  match b:
    case True{}:
      CS{1n+c, 0n}
    case False{}:
      CS{c, 1n+r}

def chunk_step(+bp: Nat, cs: ChunkState) -> ChunkState:
  match cs:
    case CS{+c, +r}:
      chunk_branch(bp, c, r, Nat.is_eq(r, bp))

def chunk_split(+n: Nat, +bp: Nat) -> ChunkState:
  match n:
    case 0n:
      CS{0n, 0n}
    case 1n+np:
      chunk_step(bp, chunk_split(np, bp))

type PrefixTag is Data:
  TagA{}
  TagB{}
  TagC{}

def tag_eq(+a: PrefixTag, +b: PrefixTag) -> Bool:
  match a b:
    case TagA{} TagA{}:
      True{}
    case TagB{} TagB{}:
      True{}
    case TagC{} TagC{}:
      True{}
    case _ _:
      False{}

def lru_insert_len(+cap: Nat, +cur: Nat) -> Nat:
  Nat.min(1n+cur, cap)

def mtp_kv_after_rollback(+pos: Nat, +drafted: Nat) -> Nat:
  Nat.sub(Nat.add(pos, drafted), drafted)

type EngineState is Data:
  State{cached_len: Nat, lock_held: Bool}

def abort_request(s: EngineState) -> EngineState:
  State{0n, False{}}

def engine_cached_len(s: EngineState) -> Nat:
  match s:
    case State{cl, _}:
      cl

def engine_lock_held(s: EngineState) -> Bool:
  match s:
    case State{_, lk}:
      lk

def total_tokens(prompt_toks: Nat, comp_toks: Nat) -> Nat:
  Nat.add(prompt_toks, comp_toks)

# ------------------------------------------------------------------------------
# 3. Formal Laws (S20.001 - S20.010)
# ------------------------------------------------------------------------------

# S20.001: Clamping never exceeds max_ctx (when reserve <= max_ctx)
law S20_001_ctx_clamp_bounded:
  for +n_prompt: Nat
  for +reserve: Nat
  for +max_ctx: Nat
  for ok: {Nat.is_le(reserve, max_ctx) == True{} : Bool}
  {Nat.is_le(clamp_prompt(n_prompt, reserve, max_ctx), max_ctx) == True{} : Bool}

def S20_001_ctx_clamp_bounded(n_prompt, reserve, max_ctx, ok):
  c = clamp_prompt(n_prompt, reserve, max_ctx)
  p1 = nat_min_le_r(n_prompt, Nat.sub(max_ctx, reserve))
  p2 = nat_le_add_self_l(reserve, Nat.sub(max_ctx, reserve))
  eq_sum = nat_le_sub_add(reserve, max_ctx, ok)
  p_comm = nat_add_comm(reserve, Nat.sub(max_ctx, reserve))
  p2a : {Nat.is_le(Nat.sub(max_ctx, reserve), Nat.add(Nat.sub(max_ctx, reserve), reserve)) == True{} : Bool} =
    %p_comm : {Nat.is_le(Nat.sub(max_ctx, reserve), _) == True{} : Bool}
    p2
  p2b : {Nat.is_le(Nat.sub(max_ctx, reserve), max_ctx) == True{} : Bool} =
    %eq_sum : {Nat.is_le(Nat.sub(max_ctx, reserve), _) == True{} : Bool}
    p2a
  nat_le_trans(c, Nat.sub(max_ctx, reserve), max_ctx, p1, p2b)

# S20.002: Clamping preserves full decode reserve budget within max_ctx
law S20_002_ctx_clamp_preserves_headroom:
  for +n_prompt: Nat
  for +reserve: Nat
  for +max_ctx: Nat
  for ok: {Nat.is_le(reserve, max_ctx) == True{} : Bool}
  {Nat.is_le(Nat.add(clamp_prompt(n_prompt, reserve, max_ctx), reserve), max_ctx) == True{} : Bool}

def S20_002_ctx_clamp_preserves_headroom(n_prompt, reserve, max_ctx, ok):
  p1 = nat_min_le_r(n_prompt, Nat.sub(max_ctx, reserve))
  p2 = nat_le_add_r(clamp_prompt(n_prompt, reserve, max_ctx), Nat.sub(max_ctx, reserve), reserve, p1)
  eq_sum = nat_le_sub_add(reserve, max_ctx, ok)
  %eq_sum : {Nat.is_le(Nat.add(clamp_prompt(n_prompt, reserve, max_ctx), reserve), _) == True{} : Bool}
  p2

# S20.003: Gate prevents 12K-into-9K output starvation (n_prompt + min_comp <= max_ctx)
law S20_003_decode_budget_prevents_starvation:
  for +n_prompt: Nat
  for +min_comp: Nat
  for +max_ctx: Nat
  for gate: {has_decode_budget(n_prompt, min_comp, max_ctx) == True{} : Bool}
  {Nat.is_le(n_prompt, max_ctx) == True{} : Bool}

def S20_003_decode_budget_prevents_starvation(n_prompt, min_comp, max_ctx, gate):
  nat_add_le_cancel_left_component(n_prompt, min_comp, max_ctx, gate)

def nat_zero_le(n: Nat) -> {Nat.is_le(0n, n) == True{} : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+_:
      {==}

# S20.004 & S20.005: Chunk Partition Completeness & Bounded Remainder (< 1 + bp)
def chunk_step_inv(+bp: Nat, +np: Nat, +c: Nat, +r: Nat, b: Bool, e_b: {b == Nat.is_eq(r, bp) : Bool}, sum_eq: {Nat.add(Nat.mul(c, 1n+bp), r) == np : Nat}, r_le: {Nat.is_le(r, bp) == True{} : Bool}) -> {Nat.add(Nat.mul(cs_chunks(chunk_branch(bp, c, r, b)), 1n+bp), cs_rem(chunk_branch(bp, c, r, b))) == 1n+np : Nat} & {Nat.is_le(cs_rem(chunk_branch(bp, c, r, b)), bp) == True{} : Bool}:
  match b:
    case True{}:
      r_eq_bp : {r == bp : Nat} = nat_is_eq_sound(r, bp, Equal.sym(Bool, True{}, Nat.is_eq(r, bp), e_b))
      mul_exp = Equal.sym(Nat, Nat.add(Nat.add(1n+bp, Nat.mul(c, 1n+bp)), 0n), Nat.add(1n+bp, Nat.mul(c, 1n+bp)), nat_add_zero(Nat.add(1n+bp, Nat.mul(c, 1n+bp))))
      comm_sym = Equal.sym(Nat, Nat.add(bp, Nat.mul(c, 1n+bp)), Nat.add(Nat.mul(c, 1n+bp), bp), nat_add_comm(bp, Nat.mul(c, 1n+bp)))
      s_sum1 : {Nat.add(bp, Nat.mul(c, 1n+bp)) == np : Nat} =
        %comm_sym : {_ == np : Nat}
        %r_eq_bp : {Nat.add(Nat.mul(c, 1n+bp), _) == np : Nat}
        sum_eq
      p_total : {Nat.add(Nat.mul(1n+c, 1n+bp), 0n) == 1n+np : Nat} =
        %mul_exp : {_ == 1n+np : Nat}
        %s_sum1 : {1n+Nat.add(bp, Nat.mul(c, 1n+bp)) == 1n+_ : Nat}
        {==}
      (p_total, nat_zero_le(bp))
    case False{}:
      s_r = Equal.sym(Nat, Nat.add(Nat.mul(c, 1n+bp), 1n+r), 1n+Nat.add(Nat.mul(c, 1n+bp), r), nat_add_succ_r(Nat.mul(c, 1n+bp), r))
      p_total : {Nat.add(Nat.mul(c, 1n+bp), 1n+r) == 1n+np : Nat} =
        %s_r : {_ == 1n+np : Nat}
        %sum_eq : {1n+Nat.add(Nat.mul(c, 1n+bp), r) == 1n+_ : Nat}
        {==}
      p_rem : {Nat.is_le(1n+r, bp) == True{} : Bool} = nat_le_and_ne_implies_succ_le(r, bp, r_le, Equal.sym(Bool, False{}, Nat.is_eq(r, bp), e_b))
      (p_total, p_rem)

def chunk_cs_step_inv(+bp: Nat, +np: Nat, cs: ChunkState, sum_eq: {Nat.add(Nat.mul(cs_chunks(cs), 1n+bp), cs_rem(cs)) == np : Nat}, r_le: {Nat.is_le(cs_rem(cs), bp) == True{} : Bool}) -> {Nat.add(Nat.mul(cs_chunks(chunk_step(bp, cs)), 1n+bp), cs_rem(chunk_step(bp, cs))) == 1n+np : Nat} & {Nat.is_le(cs_rem(chunk_step(bp, cs)), bp) == True{} : Bool}:
  match cs:
    case CS{+c, +r}:
      chunk_step_inv(bp, np, c, r, Nat.is_eq(r, bp), {==}, sum_eq, r_le)

def chunk_pair_unpack(+bp: Nat, +np: Nat, ih: {Nat.add(Nat.mul(cs_chunks(chunk_split(np, bp)), 1n+bp), cs_rem(chunk_split(np, bp))) == np : Nat} & {Nat.is_le(cs_rem(chunk_split(np, bp)), bp) == True{} : Bool}) -> {Nat.add(Nat.mul(cs_chunks(chunk_step(bp, chunk_split(np, bp))), 1n+bp), cs_rem(chunk_step(bp, chunk_split(np, bp)))) == 1n+np : Nat} & {Nat.is_le(cs_rem(chunk_step(bp, chunk_split(np, bp))), bp) == True{} : Bool}:
  (ih_sum, ih_le) = ih
  chunk_cs_step_inv(bp, np, chunk_split(np, bp), ih_sum, ih_le)

law S20_004_005_chunk_invariant:
  for +n: Nat
  for +bp: Nat
  {Nat.add(Nat.mul(cs_chunks(chunk_split(n, bp)), 1n+bp), cs_rem(chunk_split(n, bp))) == n : Nat} & {Nat.is_le(cs_rem(chunk_split(n, bp)), bp) == True{} : Bool}

def S20_004_005_chunk_invariant(n, bp):
  match n:
    case 0n:
      ({==}, nat_zero_le(bp))
    case 1n+np:
      chunk_pair_unpack(bp, np, S20_004_005_chunk_invariant(np, bp))

# S20.006: Bounded Prefix Cache capacity invariant (next <= cap when cur <= cap)
law S20_006_lru_capacity_preserved:
  for +cap: Nat
  for +cur: Nat
  for ok: {Nat.is_le(cur, cap) == True{} : Bool}
  {Nat.is_le(lru_insert_len(cap, cur), cap) == True{} : Bool}

def S20_006_lru_capacity_preserved(cap, cur, ok):
  nat_min_le_r(1n+cur, cap)

# S20.007: Distinct user isolation tags never match
law S20_007_distinct_tags_isolated:
  {tag_eq(TagA{}, TagB{}) == False{} : Bool}

def S20_007_distinct_tags_isolated():
  {==}

law S20_007_same_tag_matches:
  for +t: PrefixTag
  {tag_eq(t, t) == True{} : Bool}

def S20_007_same_tag_matches(t):
  match t:
    case TagA{}:
      {==}
    case TagB{}:
      {==}
    case TagC{}:
      {==}

# S20.008: Zero-recompute MTP rollback restores exact cursor position
law S20_008_mtp_rollback_exact:
  for +pos: Nat
  for +drafted: Nat
  {mtp_kv_after_rollback(pos, drafted) == pos : Nat}

def S20_008_mtp_rollback_exact(pos, drafted):
  nat_add_sub_cancel_r(pos, drafted)

# S20.009: Request abort unconditionally resets cached_len == 0 and releases lock
law S20_009_abort_clears_state:
  for s: EngineState
  {engine_cached_len(abort_request(s)) == 0n : Nat} & {engine_lock_held(abort_request(s)) == False{} : Bool}

def S20_009_abort_clears_state(s):
  ({==}, {==})

# S20.010: Q8_0 KV cache (1B/unit) doubles context capacity in same byte budget as FP16 (2B/unit)
law S20_010_q8_kv_doubles_ctx_slots:
  for +slots: Nat
  {Nat.mul(slots, 2n) == Nat.double(slots) : Nat}

def S20_010_q8_kv_doubles_ctx_slots(slots):
  match slots:
    case 0n:
      {==}
    case 1n+sp:
      ih = S20_010_q8_kv_doubles_ctx_slots(sp)
      %ih : {2n+Nat.mul(sp, 2n) == 2n+_ : Nat}
      {==}

law S20_010_usage_tokens_exact:
  for p: Nat
  for c: Nat
  {total_tokens(p, c) == Nat.add(p, c) : Nat}

def S20_010_usage_tokens_exact(p, c):
  {==}

# ------------------------------------------------------------------------------
# 4. Extended Formal Laws (S20.011 - S20.013):
#    FlashDecoding Split-K, Q8_0 KV Block Alignment & Bounds, Vision Token Budget
# ------------------------------------------------------------------------------

law nat_le_add_l:
  for +c: Nat
  for +a: Nat
  for +b: Nat
  for ab: {Nat.is_le(a, b) == True{} : Bool}
  {Nat.is_le(Nat.add(c, a), Nat.add(c, b)) == True{} : Bool}

def nat_le_add_l(c, a, b, ab):
  match c:
    case 0n:
      ab
    case 1n+cp:
      nat_le_add_l(cp, a, b, ab)

law nat_mul_le_r:
  for +a: Nat
  for +b: Nat
  for +w: Nat
  for ab: {Nat.is_le(a, b) == True{} : Bool}
  {Nat.is_le(Nat.mul(a, w), Nat.mul(b, w)) == True{} : Bool}

def nat_mul_le_r(a, b, w, ab):
  match a b:
    case 0n _:
      nat_zero_le(Nat.mul(b, w))
    case 1n+ap 0n:
      absurd_false_eq_true({Nat.is_le(Nat.mul(1n+ap, w), 0n) == True{} : Bool}, ab)
    case 1n+ap 1n+bp:
      ih = nat_mul_le_r(ap, bp, w, ab)
      nat_le_add_l(w, Nat.mul(ap, w), Nat.mul(bp, w), ih)

# --- Models for S20.011 - S20.013 ---

def flashdecode_splitk_total(+seq_len: Nat, +sp: Nat) -> Nat:
  Nat.add(Nat.mul(cs_chunks(chunk_split(seq_len, sp)), 1n+sp), cs_rem(chunk_split(seq_len, sp)))

def q8_block_offset(+block_idx: Nat, +block_bytes: Nat) -> Nat:
  Nat.mul(block_idx, block_bytes)

def q8_block_end(+block_idx: Nat, +block_bytes: Nat) -> Nat:
  Nat.add(q8_block_offset(block_idx, block_bytes), block_bytes)

def vision_prompt_len(+n_text: Nat, +n_img: Nat) -> Nat:
  Nat.add(n_text, n_img)

def clamp_vision_prompt(+n_text: Nat, +n_img: Nat, +reserve: Nat, +max_ctx: Nat) -> Nat:
  clamp_prompt(vision_prompt_len(n_text, n_img), reserve, max_ctx)

# S20.011a: FlashDecoding split-K partition completeness & remainder bound
# Every K-sequence of length seq_len split across positive tile width (1n+sp)
# sums back to exact seq_len with tail remainder <= sp (< 1n+sp).
law S20_011_flashdecode_splitk_complete:
  for +seq_len: Nat
  for +sp: Nat
  {flashdecode_splitk_total(seq_len, sp) == seq_len : Nat} & {Nat.is_le(cs_rem(chunk_split(seq_len, sp)), sp) == True{} : Bool}

def S20_011_flashdecode_splitk_complete(seq_len, sp):
  S20_004_005_chunk_invariant(seq_len, sp)

# S20.011b: FlashDecoding split-K tile end offset never exceeds total tiled span
law S20_011_flashdecode_splitk_tile_bounds:
  for +split_idx: Nat
  for +n_splits: Nat
  for +tile_w: Nat
  for in_range: {Nat.is_le(1n+split_idx, n_splits) == True{} : Bool}
  {Nat.is_le(Nat.add(Nat.mul(split_idx, tile_w), tile_w), Nat.mul(n_splits, tile_w)) == True{} : Bool}

def S20_011_flashdecode_splitk_tile_bounds(split_idx, n_splits, tile_w, in_range):
  p_mul = nat_mul_le_r(1n+split_idx, n_splits, tile_w, in_range)
  p_comm = nat_add_comm(tile_w, Nat.mul(split_idx, tile_w))
  %p_comm : {Nat.is_le(_, Nat.mul(n_splits, tile_w)) == True{} : Bool}
  p_mul

# S20.012a: Q8_0 KV block byte-alignment (exact contiguous stride, zero overlap/gap)
law S20_012_q8_kv_block_contiguous:
  for +block_idx: Nat
  for +block_bytes: Nat
  {q8_block_end(block_idx, block_bytes) == q8_block_offset(1n+block_idx, block_bytes) : Nat}

def S20_012_q8_kv_block_contiguous(block_idx, block_bytes):
  nat_add_comm(Nat.mul(block_idx, block_bytes), block_bytes)

# S20.012b: Q8_0 KV slot write end offset never exceeds allocated buffer size
law S20_012_q8_kv_slot_bounds:
  for +slot: Nat
  for +max_slots: Nat
  for +block_bytes: Nat
  for valid: {Nat.is_le(1n+slot, max_slots) == True{} : Bool}
  {Nat.is_le(q8_block_end(slot, block_bytes), q8_block_offset(max_slots, block_bytes)) == True{} : Bool}

def S20_012_q8_kv_slot_bounds(slot, max_slots, block_bytes, valid):
  p_mul = nat_mul_le_r(1n+slot, max_slots, block_bytes, valid)
  p_comm = nat_add_comm(block_bytes, Nat.mul(slot, block_bytes))
  %p_comm : {Nat.is_le(_, Nat.mul(max_slots, block_bytes)) == True{} : Bool}
  p_mul

# S20.013a: Vision image-token injection budget gate bounds total multimodal prompt
law S20_013_vision_budget_total_bounded:
  for +n_text: Nat
  for +n_img: Nat
  for +min_comp: Nat
  for +max_ctx: Nat
  for gate: {has_decode_budget(vision_prompt_len(n_text, n_img), min_comp, max_ctx) == True{} : Bool}
  {Nat.is_le(vision_prompt_len(n_text, n_img), max_ctx) == True{} : Bool}

def S20_013_vision_budget_total_bounded(n_text, n_img, min_comp, max_ctx, gate):
  nat_add_le_cancel_left_component(Nat.add(n_text, n_img), min_comp, max_ctx, gate)

# S20.013b: Vision image-token injection budget gate bounds injected image token count
law S20_013_vision_budget_img_bounded:
  for +n_text: Nat
  for +n_img: Nat
  for +min_comp: Nat
  for +max_ctx: Nat
  for gate: {has_decode_budget(vision_prompt_len(n_text, n_img), min_comp, max_ctx) == True{} : Bool}
  {Nat.is_le(n_img, max_ctx) == True{} : Bool}

def S20_013_vision_budget_img_bounded(n_text, n_img, min_comp, max_ctx, gate):
  p_total = nat_add_le_cancel_left_component(Nat.add(n_text, n_img), min_comp, max_ctx, gate)
  p_comm = nat_add_comm(n_text, n_img)
  p_swapped : {Nat.is_le(Nat.add(n_img, n_text), max_ctx) == True{} : Bool} =
    %p_comm : {Nat.is_le(_, max_ctx) == True{} : Bool}
    p_total
  nat_add_le_cancel_left_component(n_img, n_text, max_ctx, p_swapped)

# S20.013c: Clamped vision+text prompt preserves full decode headroom within max_ctx
law S20_013_vision_clamp_preserves_headroom:
  for +n_text: Nat
  for +n_img: Nat
  for +reserve: Nat
  for +max_ctx: Nat
  for ok: {Nat.is_le(reserve, max_ctx) == True{} : Bool}
  {Nat.is_le(Nat.add(clamp_vision_prompt(n_text, n_img, reserve, max_ctx), reserve), max_ctx) == True{} : Bool}

def S20_013_vision_clamp_preserves_headroom(n_text, n_img, reserve, max_ctx, ok):
  S20_002_ctx_clamp_preserves_headroom(vision_prompt_len(n_text, n_img), reserve, max_ctx, ok)

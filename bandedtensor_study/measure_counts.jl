# Runs the instrumented kernels (A), (B) (B-spline, banded T) and their general-basis variants
# (dense T) once per case of the selected case set (counts.jl) that fits in memory, records the
# multiply-adds executed and the Float64 entries of the intermediates allocated, and checks them
# against the closed-form counts of counts.jl (EXACT / MISMATCH).
#
# Usage: julia --project=. -t <threads> measure_counts.jl <sweep> [kernels, default "B,A,Bgen,Agen"]
# Environment:
#   CASESET  "local" (default) or "cluster", see counts.jl
#   MEM_GB   memory budget in GB; cases whose estimated peak exceeds it are skipped (default 20).
#            Cases above MEMCAP[CASESET] (counts.jl; 300 GB for "cluster") are always excluded.
#   OUT      output CSV (default results/counts_measured.csv for local,
#            results/cluster/counts_measured_<sweep>.csv for cluster)
# Appends to OUT and skips cases that are already in OUT, so an interrupted run can be resumed.
include(joinpath(@__DIR__, "counts.jl")); include(joinpath(@__DIR__, "generalbasis.jl"))
BLAS.set_num_threads(Threads.nthreads())
const SWEEP = ARGS[1]
const KS = length(ARGS) > 1 ? split(ARGS[2], ",") : ["B", "A", "Bgen", "Agen"]
const BUDGET = parse(Float64, get(ENV, "MEM_GB", "20")) * 1e9
const OUT = get(ENV, "OUT", CASESET == "local" ? joinpath(RESULTS, "counts_measured.csv") :
                            joinpath(RESULTS, CASESET, "counts_measured_$SWEEP.csv"))
const HEADER = "sweep,kernel,N,order,r,s,madds,storage_bytes,madds_counted,storage_counted,seconds,threads"
mkpath(dirname(OUT))

# cases already measured (resume)
done = Set{NTuple{5,String}}()
if isfile(OUT)
    L = readlines(OUT); h = split(L[1], ",")
    for l in L[2:end]
        isempty(l) && continue
        d = Dict(zip(h, split(l, ",")))
        push!(done, (d["sweep"], d["kernel"], d["N"], d["order"], d["r"]))
    end
end

@printf("case set %s, sweep %s, kernels %s, budget %.0f GB, %d threads, output %s\n",
        CASESET, SWEEP, join(KS, ","), BUDGET / 1e9, Threads.nthreads(), OUT)
fresh = !isfile(OUT)
open(OUT, "a") do io
    fresh && println(io, HEADER)
    for (sw, N, order, r) in CASES
        sw == SWEEP || continue
        s = r
        C = Dict(k => (ops, mem) for (k, ops, mem) in counts(N, order, r, s))
        io_bytes = 8 * (N^3 * r * s + N^3 * (r + s))                  # output + coefficients
        S = nothing; T = nothing; dtilde = nothing; dbar = nothing
        for k in KS
            (sw, k, string(N), string(order), string(r)) in done && continue
            ops_c, mem_c = C[k]
            need = io_bytes + 8 * mem_c * (k == "Bgen" ? 2 : 1)          # Bgen: @tensor copies P once more
            k == "Bgen" && (need += 8 * N^4 * (r + s))                # @tensor permute copies of X, Y
            if need > MEMCAP[CASESET]
                @printf("%s %-4s N=%3d k=%d r=%2d  excluded (needs ≈ %.1f GB > case-set limit %.0f GB)\n", sw, k, N, order, r, need / 1e9, MEMCAP[CASESET] / 1e9); continue
            elseif need > BUDGET
                @printf("%s %-4s N=%3d k=%d r=%2d  skipped (needs ≈ %.1f GB)\n", sw, k, N, order, r, need / 1e9); continue
            end
            if T === nothing   # set up once per case, only if some kernel runs
                S = galerkin_set(basis_with_N(N, order)); T = (S.T100, S.T010, S.T000)
                Random.seed!(0); dtilde = rand(N, N, N, r); dbar = rand(N, N, N, s)
            end
            out = zeros(N, N, N, r, s); ctr = OpCounter()
            t = @elapsed begin
                if k == "B"
                    apply_tensor_kron_v_banded!(out, dtilde, dbar, T...; counter = ctr)
                elseif k == "A"
                    apply_tensor_kron_v_lstep1!(out, dtilde, dbar, T...; counter = ctr)
                else
                    D = collect.(T)
                    (k == "Bgen" ? lstep2_general! : lstep1_general!)(out, dtilde, dbar, D...; counter = ctr)
                end
            end
            m, e = ctr.madds[], ctr.entries[]
            println(io, join(string.((sw, k, N, order, r, s, m, 8e, ops_c, 8mem_c, t, Threads.nthreads())), ",")); flush(io)
            @printf("%s %-4s N=%3d k=%d r=%2d  madds %.4e (counted %.4e)  storage %.3e B (counted %.3e)  %s  %.1f s\n",
                    sw, k, N, order, r, m, ops_c, 8e, 8mem_c, (m == ops_c && e == mem_c) ? "EXACT" : "MISMATCH", t)
            out = nothing; GC.gc()
        end
    end
end

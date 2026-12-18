# Figure bsplines-vs-general_complexity: complexity of (A) = eq:colltermLstep1 and (B) = eq:colltermLstep2, each for
# B-splines (banded T) and for a general basis (dense T). Only values measured with the instrumented kernels
# (measure_counts.jl) are plotted.
# Columns: floating point operations (2 per multiply-add), storage of the intermediates. Rows: N, r, k sweeps.
# Markers are measured values. Solid lines: least-squares power law in log-log space through the NFIT
# largest measured values of each variant, drawn over the whole sweep, so that they extrapolate where a
# variant was not measured (memory); the legends give their slopes. Dotted lines: the expected scalings
# x^e (exponents in expo), one grey line per distinct exponent, fanning out from a common point below all
# data at the bottom of each panel and labelled with the exponent.
#
# Usage: julia --project=. plot_complexity.jl [name] [measured csv ...]
#   default: name = bsplines-vs-general_complexity, csv = results/counts_measured.csv (local run)
#   cluster: julia --project=. plot_complexity.jl bsplines-vs-general_complexity_cluster results/cluster/*.csv
# Writes figs/<name>.{svg,png,pdf}, results/<name>_exponents.csv (fitted log-log slopes) and
# results/<name>_extrapolated.csv (fit and expected scaling where a variant was not measured).
ENV["MPLBACKEND"] = "Agg"
using PyPlot, Printf

const RESULTS = joinpath(@__DIR__, "results")
const FIGS = joinpath(@__DIR__, "figs"); mkpath(FIGS)
const NAME = length(ARGS) >= 1 ? ARGS[1] : "bsplines-vs-general_complexity"
const FILES = length(ARGS) >= 2 ? ARGS[2:end] : [joinpath(RESULTS, "counts_measured.csv")]
const NFIT = 3   # slopes are fitted over the NFIT largest values of each sweep
const KERNELS = ("A", "Agen", "B", "Bgen")
const COL = Dict("A" => "#2a78d6", "Agen" => "#0d366b", "B" => "#e0812f", "Bgen" => "#8a3c00")
const LAB = Dict("B" => "(B) B-spline", "Bgen" => "(B) general", "A" => "(A) B-spline", "Agen" => "(A) general")
const MK = Dict("A" => "o", "Agen" => "o", "B" => "s", "Bgen" => "s")
const LS = Dict("B" => "-", "Bgen" => "--", "A" => "-", "Agen" => "--")
const GAP = 4   # the expected-scaling lines lie at least this factor below all plotted values
const SYM = Dict("N" => "N_v", "r" => "r", "k" => "k")
const INK = "#0b0b0b"; const INK2 = "#52514e"; const GRID = "#e4e3df"

rc("font", family = "DejaVu Sans", size = 10)
rc("axes", edgecolor = INK2, labelcolor = INK, titlesize = 11, titleweight = "bold", grid = true, axisbelow = true)
rc("axes.spines", top = false, right = false)
rc("grid", color = GRID, linewidth = 0.8)
rc("xtick", color = INK2); rc("ytick", color = INK2)
rc("legend", frameon = false, fontsize = 8)
rc("lines", linewidth = 2, markersize = 5)

rows = Dict{SubString{String},SubString{String}}[]
for f in FILES
    L = readlines(f); h = split(L[1], ",")
    append!(rows, [Dict(zip(h, split(l, ","))) for l in L[2:end] if !isempty(l)])
end
# Number in column c of the row r
num(r, c) = parse(Float64, r[c])
for m in rows   # the measurement must agree exactly with the closed-form counts of counts.jl
    (m["madds"] == m["madds_counted"] && m["storage_bytes"] == m["storage_counted"]) ||
        @warn "measured ≠ counted" m
end

# (sweep, x column, x label, transform for fit/reference, fixed parameters)
sweeps = [("N", "N", "\$N_v\$ (basis functions per direction", x -> x, ("order" => "k", "r" => "r")),
          ("r", "r", "rank \$r\$ (", x -> x, ("N" => "N_v", "order" => "k")),
          ("k", "order", "B-spline order \$k\$ (", x -> 2x - 1, ("N" => "N_v", "r" => "r"))]
# Expected exponents (dominant terms):
#   (A) B-spline: O(N⁴k²r²) ops, O(N⁴r²) storage
#   (B) B-spline: O(N³k³r²) ops, O(N³k²r) storage (+ the N³r² output, preallocated, not counted)
#   (A) general:  O(N⁶r²) ops, O(N⁴r²) storage
#   (B) general:  O(N⁶(r² + r)) ops, O(N⁵r) storage
expo = Dict(("B", "madds") => (N = 3, r = 2, k = 3), ("B", "alloc") => (N = 3, r = 1, k = 2),
            ("A", "madds") => (N = 4, r = 2, k = 2), ("A", "alloc") => (N = 4, r = 2, k = 0),
            ("Bgen", "madds") => (N = 6, r = 2, k = 0), ("Bgen", "alloc") => (N = 5, r = 1, k = 0),
            ("Agen", "madds") => (N = 6, r = 2, k = 0), ("Agen", "alloc") => (N = 4, r = 2, k = 0))
metrics = [("madds", "madds", "floating point operations", "Floating point operations"),
           ("alloc", "storage_bytes", "storage [bytes]", "Storage of intermediates")]

# least-squares fit log y = a + p log x; returns (p, a)
function fitpow(x, y)
    lx = log.(x); ly = log.(y); mx = sum(lx) / length(lx); my = sum(ly) / length(ly)
    p = sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2)
    return p, my - p * mx
end

fits = []; extra = []
fig, axs = subplots(3, 2, figsize = (10, 12))
for (jc, (sw, xcol, xlab, tf, fixed)) in enumerate(sweeps)
    R = filter(r -> r["sweep"] == sw && r["kernel"] in KERNELS, rows)
    isempty(R) && continue
    xs = sort(unique(num.(R, xcol)))
    fx = join(["\$$s = $(Int(num(R[1], c)))\$" for (c, s) in fixed], ", ")
    xlabel = sw == "N" ? "$xlab; $fx)" : "$xlab$fx)"
    for (ic, (mkey, mcol, ylab, ctitle)) in enumerate(metrics)
        ax = axs[jc, ic]
        dmin = fill(Inf, length(xs)); es = Int[]   # lowest plotted value per sweep value; expected exponents
        for k in KERNELS
            Rk = sort(filter(r -> r["kernel"] == k, R), by = r -> num(r, xcol))
            isempty(Rk) && continue
            x = num.(Rk, xcol); y = num.(Rk, mcol) .* (mkey == "madds" ? 2 : 1)   # 1 multiply-add = 2 flops
            sel = max(1, length(x) - NFIT + 1):length(x)
            p, a = length(sel) >= 2 ? fitpow(tf.(x[sel]), y[sel]) : (NaN, NaN)
            e = getfield(expo[(k, mkey)], Symbol(sw))
            push!(fits, (sw, k, mkey, p, e))
            mfc = LS[k] == "-" ? COL[k] : "white"
            # measured values: markers only
            ax.loglog(x, y, color = COL[k], ls = "none", marker = MK[k], mfc = mfc, ms = 6,
                      label = @sprintf("%s  (slope %.2f, expected %d)", LAB[k], p, e))
            # least-squares power law through the NFIT largest measured values, over the whole sweep;
            # beyond the measured values it is the extrapolation
            yf = exp.(a .+ p .* log.(tf.(xs)))
            ax.loglog(xs, yf, color = COL[k], lw = 1.5, ls = "-")
            dmin .= min.(dmin, yf); for (xi, yi) in zip(x, y) j = findfirst(==(xi), xs); dmin[j] = min(dmin[j], yi) end
            e in es || push!(es, e)
            c = sum(log.(y[sel]) .- e .* log.(tf.(x[sel]))) / length(sel)   # expected scaling fitted (CSV only)
            for v in filter(v -> v > x[end], xs)   # sweep values this variant was not measured at
                push!(extra, (sw, k, mkey, Int(v), exp(a + p * log(tf(v))), exp(c + e * log(tf(v)))))
            end
        end
        # expected scalings: grey dotted lines (one per distinct exponent) starting from a common point at
        # the bottom left, placed a factor GAP below everything plotted, labelled with the exponent
        t = tf.(xs) ./ tf(xs[1])
        y0 = minimum(minimum(dmin ./ t .^ e) for e in es) / GAP
        for e in sort(es)
            ax.loglog(xs, y0 .* t .^ e, color = INK2, lw = 1.5, ls = ":")
            ax.annotate(string("\$", SYM[sw], e == 1 ? "" : "^{$e}", "\$"), (xs[end], y0 * t[end]^e),
                        xytext = (4, 0), textcoords = "offset points", ha = "left", va = "center",
                        color = INK, fontsize = 10)
        end
        xt = sw == "N" ? filter(v -> xs[1] <= v <= xs[end], [16, 32, 64, 128, 256]) : xs
        ax.set_xticks(xt); ax.set_xticklabels(string.(Int.(xt)))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel); ax.set_ylabel(ylab)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * (hi / lo)^0.5)   # headroom for the legend
        ax.plot([], [], color = INK2, lw = 1.5, ls = "-", label = "least-squares fit")
        ax.plot([], [], color = INK2, lw = 1.5, ls = ":", label = "expected scaling")
        ax.set_xlim(xs[1] / 1.08, xs[end] * 1.3)   # room for the exponent labels at the line ends
        ax.legend(loc = "upper left")
        jc == 1 && ax.set_title(ctitle)
    end
end
fig.tight_layout()
for ext in ("svg", "png", "pdf")
    fig.savefig(joinpath(FIGS, "$NAME.$ext"), dpi = 150, facecolor = "white", bbox_inches = "tight")
end
open(joinpath(RESULTS, "$(NAME)_exponents.csv"), "w") do io
    println(io, "sweep,kernel,metric,slope,expected")
    for f in fits
        println(io, join(string.(f), ","))
    end
end
open(joinpath(RESULTS, "$(NAME)_extrapolated.csv"), "w") do io
    println(io, "sweep,kernel,metric,x,fit,expected")   # least-squares fit and expected scaling fitted to the same values; madds: flops, alloc: bytes
    for f in extra
        println(io, join(string.(f), ","))
    end
end
for f in fits
    @printf("%-2s %-5s %-6s %5.2f  (expected %d)\n", f...)
end
println("wrote figs/$NAME, results/$(NAME)_exponents.csv and _extrapolated.csv from ", join(basename.(FILES), ", "))

# Convergence of the 3D Rosenbluth potentials of a Gaussian: relative L2 errors of φ, ∂φ/∂v_x, ψ, ∂²ψ/∂v_x²
# and ∂²ψ/∂v_x∂v_z versus N_v (B-splines per direction = Fourier points per direction), for B-splines with the
# full 5D boundary tensors and for Fourier (shifted, padded and shifted). Dotted lines: N_v^-p with the
# expected B-spline orders p (order 4: 4 for φ and ψ, 3 for ∂φ, 2 for the second derivatives of ψ).
#
# Usage: julia plot_convergence.jl [csv ...]      (default: results/convergence_N*.csv)
# Writes figs/rosenbluth_convergence.{svg,pdf,png} and rosenbluth_convergence_slopes.csv next to the (first) CSV.
ENV["MPLBACKEND"] = "Agg"
using PyPlot, Printf

const HERE = @__DIR__
files = isempty(ARGS) ? filter(f -> occursin(r"^convergence_N\d+\.csv$", f), readdir(joinpath(HERE, "results"))) : ARGS
files = [isabspath(f) || isfile(f) ? f : joinpath(HERE, "results", f) for f in files]
isempty(files) && error("no results/convergence_N*.csv found")

# rows: Nv_bsplines,Nv_fourier,N_eval,boundary,"method",5 errors,time
rows = []
for f in files, l in readlines(f)[2:end]
    m = match(r"^(\d+),(\d+),(\d+),([^,]+),\"([^\"]+)\",(.*)$", l)
    m === nothing && continue
    vals = parse.(Float64, split(m[6], ","))
    push!(rows, (N = parse(Int, m[1]), method = m[5], errs = vals[1:5], time = vals[6]))
end

quantities = ["\$\\varphi\$", "\$\\partial_{v_x} \\varphi\$", "\$\\psi\$", "\$\\partial_{v_x}^2 \\psi\$",
              "\$\\partial_{v_x} \\partial_{v_z} \\psi\$"]
expected = [4, 3, 4, 2, 2]
methods = [("B-splines", "B-splines", "#2a78d6", "o"),
           ("Fourier (shifted)", "Fourier (shifted)", "#e0812f", "s"),
           ("Fourier (padded, shifted)", "Fourier (padded 3x, shifted)", "#2e9e5b", "^")]

rc("font", family = "DejaVu Sans", size = 11)
rc("axes", grid = true, axisbelow = true); rc("axes.spines", top = false, right = false)
rc("grid", color = "#e4e3df", linewidth = 0.8); rc("lines", linewidth = 2, markersize = 6)

# Exponent p of the least-squares fit y = c x^p in log-log space
fitpow(x, y) = (lx = log.(x); ly = log.(y); mx = sum(lx)/length(lx);
                sum((lx .- mx) .* (ly .- sum(ly)/length(ly))) / sum((lx .- mx) .^ 2))
slopes = []
fig, axs = subplots(2, 3, figsize = (16, 9.5))
panels = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
for (q, (i, j)) in enumerate(panels)
    ax = axs[i, j]
    for (key, label, col, mk) in methods
        R = sort(filter(r -> r.method == key, rows), by = r -> r.N)
        isempty(R) && continue
        N = [r.N for r in R]; e = [r.errs[q] for r in R]
        ax.loglog(N, e, color = col, marker = mk, label = label)
        if length(N) >= 2
            p = -fitpow(N[end-1:end], e[end-1:end])   # slope over the two largest N_v
            push!(slopes, (quantities[q], key, p, expected[q]))
        end
        if key == "B-splines"   # expected order, through the B-spline value at the largest N_v, shifted down
            Nref = Float64.(N); ax.loglog(Nref, 0.3 * e[end] .* (Nref ./ N[end]) .^ (-expected[q]), color = "#52514e", ls = ":", lw = 1.5)
            ax.annotate("\$N_v^{-$(expected[q])}\$", (Nref[1], 0.3 * e[end] * (Nref[1] / N[end])^(-expected[q])),
                        xytext = (-4, 0), textcoords = "offset points", ha = "right", va = "center", color = "#0b0b0b")
        end
    end
    Ns = sort(unique([r.N for r in rows]))
    ax.set_xticks(Ns); ax.set_xticklabels(string.(Ns)); ax.minorticks_off()
    ax.set_xlim(Ns[1] / 1.25, Ns[end] * 1.1)
    ax.set_xlabel("\$N_v\$ (B-splines / Fourier points per direction)")
    ax.set_ylabel("relative \$L^2\$ error")
    ax.set_title(quantities[q], fontsize = 14)
end
axs[2, 3].axis("off")
axs[1, 1].plot([], [], color = "#52514e", ls = ":", lw = 1.5, label = "expected B-spline order")
handles = [h for h in axs[1, 1].get_lines() if !startswith(h.get_label(), "_")]
axs[2, 3].legend(handles, [h.get_label() for h in handles], loc = "center", frameon = false, fontsize = 13)
fig.tight_layout()
mkpath(joinpath(HERE, "figs"))
for ext in ("svg", "pdf", "png")
    fig.savefig(joinpath(HERE, "figs", "rosenbluth_convergence.$ext"), dpi = 150, facecolor = "white", bbox_inches = "tight")
end
open(joinpath(dirname(abspath(files[1])), "rosenbluth_convergence_slopes.csv"), "w") do io
    println(io, "quantity,method,slope,expected_bsplines")
    for s in slopes
        println(io, "\"$(s[1])\",\"$(s[2])\",$(s[3]),$(s[4])")
    end
end
for s in slopes
    @printf("%-40s %-26s slope %5.2f  (B-splines expected %d)\n", s[1], s[2], s[3], s[4])
end
println("wrote figs/rosenbluth_convergence.{svg,pdf,png} from ", join(basename.(files), ", "))

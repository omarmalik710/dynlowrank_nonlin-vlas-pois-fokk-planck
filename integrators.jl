module Integrators

function forwardeuler(rhs_f::Function,f0::AbstractArray{Float64,N},dt::Float64) where N <: Any
    fnew = f0 .+ dt.*rhs_f(f0)
    return fnew
end

function rungekutta(rhs_f::Function,f0::AbstractArray{Float64,N},dt::Float64) where N <: Any
    k1 = rhs_f(f0)
    k2 = rhs_f(f0 .+ 0.5*dt.*k1)
    k3 = rhs_f(f0 .+ 0.5*dt.*k2)
    k4 = rhs_f(f0 .+ dt.*k3)
    fnew = f0 .+ dt.*(k1.+(2).*k2.+(2).*k3.+k4)/6
    return fnew
end

function rungekutta_ssp(rhs_f::Function,f0::AbstractArray{Float64,N},dt::Float64) where N <: Any
    am = [3/8, 1/3, 1/4, 1/24]
    f1 = f0 .+ dt*rhs_f(f0)
    f2 = f1 .+ dt*rhs_f(f1)
    f3 = f2 .+ dt*rhs_f(f2)
    f4 = am[1]*f0 .+ am[2]*f1 .+ am[3]*f2 .+
         am[4]*(f3 .+ dt*rhs_f(f3))
    return f4
end

function cranknic(f0::AbstractMatrix{Float64},M::AbstractMatrix{Float64},G::AbstractMatrix{Float64},dt::Float64)
    Mt = M .- dt*G
    Gt = M .+ dt*G
    fnew = Mt\(Gt*f0)
    return fnew
end

end

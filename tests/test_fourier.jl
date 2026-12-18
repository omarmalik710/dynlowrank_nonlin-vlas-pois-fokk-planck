module FourierTests
    using ..Test
    using ..LinearAlgebra
    using ..FFTW
    using ..Structs
    using ..Initialize
    using ..Fourier
    using ..InnerProducts
    include("./test_fourier1D.jl")
    include("./test_fourier3D.jl")

    # All tests of the Fourier basis, in 1D and 3D
    function runtests_fourier()
        runtests_fourier1D()
        runtests_fourier3D()
    end
end
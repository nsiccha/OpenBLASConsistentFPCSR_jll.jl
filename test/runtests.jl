using OpenBLASConsistentFPCSR_jll, Libdl, Test

@testset "OpenBLAS wrapper and ILP64 entry points" begin
    @test OpenBLASConsistentFPCSR_jll.is_available()
    handle = Libdl.dlopen(libopenblas)
    config = unsafe_string(ccall(
        Libdl.dlsym(handle, :openblas_get_config64_), Cstring, ()))
    @test occursin("OpenBLAS 0.3.34", config)
    @test occursin("USE64BITINT", config)

    get_threads = Libdl.dlsym(handle, :openblas_get_num_threads64_)
    set_threads = Libdl.dlsym(handle, :openblas_set_num_threads64_)
    previous_threads = ccall(get_threads, Cint, ())
    try
        ccall(set_threads, Cvoid, (Cint,), 1)
        @test ccall(get_threads, Cint, ()) == 1
        A = [1.0 2.0; 3.0 4.0]
        B = [5.0 6.0; 7.0 8.0]
        C = zeros(2, 2)
        ccall(Libdl.dlsym(handle, :dgemm_64_), Cvoid,
              (Ref{UInt8}, Ref{UInt8}, Ref{Int64}, Ref{Int64}, Ref{Int64},
               Ref{Float64}, Ptr{Float64}, Ref{Int64}, Ptr{Float64}, Ref{Int64},
               Ref{Float64}, Ptr{Float64}, Ref{Int64}),
              'N', 'N', 2, 2, 2, 1.0, A, 2, B, 2, 0.0, C, 2)
        @test C == [19.0 22.0; 43.0 50.0]
    finally
        ccall(set_threads, Cvoid, (Cint,), previous_threads)
    end
end

using Pkg
using Scratch

DECAES_UUID = Base.UUID("d84fb938-a666-558e-89d9-d531edc6724f")
DECAES_INFO = Pkg.project().uuid == DECAES_UUID ? nothing : Pkg.dependencies()[DECAES_UUID]
DECAES_SOURCE = normpath(@__DIR__, "..")
DECAES_COMPILE_APP = get(ENV, "DECAES_COMPILE_APP", nothing) == "true"

if DECAES_COMPILE_APP
    DECAES_PROJECT_SOURCE = joinpath(DECAES_SOURCE, "api", "DECAESApp")
    DECAES_PROJECT_SCRATCH = get_scratch!(DECAES_UUID, "App")

    @info "DECAES: Copying environment into a scratch directory: $(DECAES_PROJECT_SOURCE)"
    ispath(DECAES_PROJECT_SCRATCH) && rm(DECAES_PROJECT_SCRATCH; force = true, recursive = true)
    cp(DECAES_PROJECT_SOURCE, DECAES_PROJECT_SCRATCH; force = true)
    chmod(joinpath(DECAES_PROJECT_SCRATCH, "Project.toml"), 0o644)
else
    DECAES_PROJECT_SCRATCH = get_scratch!(DECAES_UUID, "CLI")
    ispath(DECAES_PROJECT_SCRATCH) && rm(DECAES_PROJECT_SCRATCH; force = true, recursive = true)
    mkpath(DECAES_PROJECT_SCRATCH)
end

@info "DECAES: Instantiating environment: $(DECAES_PROJECT_SCRATCH)"
cd(DECAES_PROJECT_SCRATCH)
Pkg.activate(DECAES_PROJECT_SCRATCH)

if DECAES_INFO === nothing || DECAES_INFO.is_tracking_path
    @info "DECAES: Developing from path: $(DECAES_SOURCE)"
    Pkg.develop(; path = DECAES_SOURCE)
elseif DECAES_INFO.is_tracking_repo
    @info "DECAES: Adding from repo: $(DECAES_INFO.git_source)#$(DECAES_INFO.git_revision)"
    Pkg.add(; name = "DECAES", uuid = DECAES_UUID, url = DECAES_INFO.git_source, rev = DECAES_INFO.git_revision)
else
    @info "DECAES: Adding registered version: $(DECAES_INFO.version)"
    Pkg.add(; name = "DECAES", uuid = DECAES_UUID, version = DECAES_INFO.version)
end
Pkg.instantiate()
Pkg.status()

if DECAES_COMPILE_APP
    @info "DECAES: Building App"
    include(joinpath(DECAES_PROJECT_SCRATCH, "app_builder.jl"))
else
    @info "DECAES: Building CLI"
    include(joinpath(DECAES_SOURCE, "api", "DECAESCLI", "cli_builder.jl"))
end

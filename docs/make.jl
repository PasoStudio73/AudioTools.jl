using AudioTools
using Documenter

DocMeta.setdocmeta!(AudioTools, :DocTestSetup, :(using AudioTools); recursive=true)

makedocs(;
    modules=[AudioTools],
    authors="PasoStudio73 <paso.studio73@gmail.com> and contributors",
    sitename="AudioTools.jl",
    format=Documenter.HTML(;
        canonical="https://PasoStudio73.github.io/AudioTools.jl",
        edit_link="main",
        assets=String[],
        # the API reference is one autodocs page (index.md)
        size_threshold=300 * 2^10,
    ),
    pages=[
        "Home" => "index.md",
        "Voice quality" => "voice_quality.md",
        "Voice dynamics" => "voice_dynamics.md",
    ],
)

deploydocs(;
    repo="github.com/PasoStudio73/AudioTools.jl",
    devbranch="main",
)

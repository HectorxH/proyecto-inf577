{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };
  outputs =
    {
      nixpkgs,
      flake-utils,
      ...
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        python = pkgs.python312.withPackages (py: [
          py.torchWithCuda
        ]);
      in
      {
        devShell = pkgs.mkShell rec {
          buildInputs = with pkgs; [
            stdenv.cc.cc.lib
            cudatoolkit
            cudaPackages.cudnn
            cudaPackages.cuda_cudart
            python
          ];
          packages = with pkgs; [
            uv
            basedpyright
            ruff

            # LaTeX
            texliveFull
            zathura
            texlab

            # Quarto
            quarto

            # Data
            duckdb
          ];

          # UV
          UV_PYTHON_PREFERENCE = "only-system";
          UV_PYTHON = "${python}";

          MPLBACKEND = "module://matplotlib-backend-wezterm";

          CUDA_PATH = pkgs.cudatoolkit;
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (buildInputs ++ [ "/run/opengl-driver" ]);

          shellHook = ''
            [ -f  .env ] && set -a && . .env && set +a
            [ -d .venv ] && source .venv/bin/activate
          '';
        };
      }
    );
}

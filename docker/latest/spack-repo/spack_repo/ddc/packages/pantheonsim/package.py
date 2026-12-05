# Copyright (C) The DDC development team, see COPYRIGHT.md file
#
# SPDX-License-Identifier: MIT

from spack_repo.builtin.build_systems.cmake import CMakeBuilder, CMakePackage

from spack.package import *


class Pantheonsim(CMakePackage):
    """PantheonSim runs CUDA and HIP programs on a CPU, with no GPU, by supplying
    drop-in driver, runtime and library files and profiles of ~48 NVIDIA and AMD
    GPU models. Run a program with ``vgpu run ./app``."""

    homepage = "https://pantheonsim.com"
    git = "https://github.com/pantheongpu/pantheonsim.git"

    license("Apache-2.0")

    version("main", branch="main")
    version("0.2.1", tag="v0.2.1", commit="d91a876715890676e77a723797bf97b2426c80ad")

    variant("cuda", default=False, description="Build the CUDA runtime and library shims")
    variant("cudnn", default=False, when="+cuda", description="Build the cuDNN shim")
    variant("lto", default=True, description="Link-time optimization in Release builds")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("cmake@3.20:", type="build")
    depends_on("cuda@12:", when="+cuda")
    depends_on("python@3:", type="build", when="+cuda")
    depends_on("cudnn@9", when="+cudnn")

    conflicts("%gcc@:11", msg="PantheonSim needs GCC 12 or newer")
    conflicts("%clang@:16", msg="PantheonSim needs Clang 17 or newer")
    conflicts("platform=darwin")
    conflicts("platform=windows")

    def cmake_args(self):
        args = [
            self.define_from_variant("VGPU_LTO", "lto"),
            # No downloads at configure time.
            self.define("VGPU_FETCH_CUDNN_HEADERS", False),
        ]
        if self.spec.satisfies("+cuda"):
            args.append(self.define("CUDA_ABI_INCLUDE", self.spec["cuda"].prefix.include))
            args.append(self.define("VGPU_PYTHON", self.spec["python"].command.path))
        else:
            # Set but false: CMake skips the search for a system CUDA.
            args.append(self.define("CUDA_ABI_INCLUDE", "OFF"))
        if self.spec.satisfies("+cudnn"):
            args.append(self.define("CUDNN_INCLUDE", self.spec["cudnn"].prefix.include))
        return args

    def setup_run_environment(self, env: EnvironmentModifications) -> None:
        env.set("VGPU_SHIM_DIR", self.prefix.shim)


class CMakeBuilder(CMakeBuilder):
    def install(self, pkg, spec, prefix):
        # Upstream has no CMake install() rules; this script is how it packages a build.
        Executable(join_path(self.root_cmakelists_dir, "scripts", "package-build.sh"))(
            self.build_directory, prefix
        )

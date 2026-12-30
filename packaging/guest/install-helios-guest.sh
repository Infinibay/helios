#!/usr/bin/env bash
# Unattended Linux guest installer for the Helios paravirtualized Vulkan 1.3 ICD
# and Mesa Zink OpenGL 4.6 acceleration stack.
#
# Supports:
#   DESTDIR=/tmp/stage ./install-helios-guest.sh --lib ./target/release/libhelios_vk_icd.so --no-deps
#   sudo ./install-helios-guest.sh --lib /path/to/libhelios_vk_icd.so
#   sudo ./install-helios-guest.sh --uninstall
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESTDIR="${DESTDIR:-}"
LIB_SRC=""
CUDA_LIB_SRC=""
AGENT_SRC=""
CTL_SRC=""
UNINSTALL=0
NO_DEPS=0
ENABLE_GLOBAL_ZINK=1
PRESENT_MODE="${HELIOS_PRESENT_MODE:-hybrid}"
TRANSPORT="${HELIOS_TRANSPORT:-auto}"
TARGET_USER="${SUDO_USER:-}"

usage() {
  cat <<'EOF'
Usage: install-helios-guest.sh [OPTIONS]

Options:
  --lib <path>          Path to libhelios_vk_icd.so (auto-detected if omitted)
  --cuda-lib <path>     Path to libhelios_cuda_icd.so (auto-detected if present)
  --agent <path>        Path to helios-guest-agent binary (auto-detected if present)
  --ctl <path>          Path to helios-ctl binary (auto-detected if present)
  --destdir <dir>       Stage installation under <dir> (or set DESTDIR env var)
  --present-mode <mode> Default HELIOS_PRESENT_MODE (hybrid|direct|readback|tcp)
  --transport <mode>    Default HELIOS_TRANSPORT (auto|shm|vsock|tcp)
  --user <username>     Add <username> to video/render groups for non-root ivshmem
  --global-zink         Enable Mesa Zink for desktop OpenGL apps while excluding KMS
                        compositors (GNOME Shell / GDM / KWin / SDDM) via systemd drop-ins (default)
  --no-zink             Disable automatic Mesa Zink (use /usr/local/bin/helios-gl <app> manually)
  --no-deps             Skip distro package installation (for offline/staged installs)
  --uninstall           Remove Helios guest ICD, CUDA shim, broker agent, udev rules, and env files
  -h, --help            Show this help message
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "ERROR: option '$2' requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lib)
      require_arg $# "$1"
      LIB_SRC="$2"
      shift 2
      ;;
    --cuda-lib)
      require_arg $# "$1"
      CUDA_LIB_SRC="$2"
      shift 2
      ;;
    --agent)
      require_arg $# "$1"
      AGENT_SRC="$2"
      shift 2
      ;;
    --ctl)
      require_arg $# "$1"
      CTL_SRC="$2"
      shift 2
      ;;
    --destdir)
      require_arg $# "$1"
      DESTDIR="$2"
      shift 2
      ;;
    --present-mode)
      require_arg $# "$1"
      PRESENT_MODE="$2"
      shift 2
      ;;
    --transport)
      require_arg $# "$1"
      TRANSPORT="$2"
      shift 2
      ;;
    --user)
      require_arg $# "$1"
      TARGET_USER="$2"
      shift 2
      ;;
    --global-zink)
      ENABLE_GLOBAL_ZINK=1
      shift
      ;;
    --no-zink)
      ENABLE_GLOBAL_ZINK=0
      shift
      ;;
    --no-deps)
      NO_DEPS=1
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)
    MULTIARCH="x86_64-linux-gnu"
    ICD_ARCH="x86_64"
    ;;
  aarch64|arm64)
    MULTIARCH="aarch64-linux-gnu"
    ICD_ARCH="aarch64"
    ;;
  *)
    MULTIARCH="${ARCH}-linux-gnu"
    ICD_ARCH="${ARCH}"
    ;;
esac

if [[ -d "${DESTDIR}/usr/lib/${MULTIARCH}" ]] || [[ -d "/usr/lib/${MULTIARCH}" ]]; then
  LIB_DIR="/usr/lib/${MULTIARCH}"
elif [[ -d "/usr/lib64" ]]; then
  LIB_DIR="/usr/lib64"
else
  LIB_DIR="/usr/lib/${MULTIARCH}"
fi

ICD_DIR="/usr/share/vulkan/icd.d"
ICD_JSON_PATH="${ICD_DIR}/helios_icd.${ICD_ARCH}.json"
LEGACY_ICD_JSON_PATH="${ICD_DIR}/helios_icd.json"
LIB_DEST_PATH="${LIB_DIR}/libhelios_vk_icd.so"
CUDA_DEST_PATH="${LIB_DIR}/libhelios_cuda_icd.so"
UDEV_RULE_PATH="/etc/udev/rules.d/90-helios-ivshmem.rules"
ETC_ENV_PATH="/etc/environment"
ENV_D_PATH="/etc/environment.d/60-helios-gpu.conf"
LEGACY_ENV_D_PATH="/etc/environment.d/50-helios.conf"
PROFILE_PATH="/etc/profile.d/helios-gpu.sh"
LEGACY_PROFILE_PATH="/etc/profile.d/helios.sh"
XSESSION_D_PATH="/etc/X11/Xsession.d/60helios-gpu"
GL_WRAPPER_PATH="/usr/local/bin/helios-gl"
AGENT_DEST_PATH="/usr/local/bin/helios-guest-agent"
CTL_DEST_PATH="/usr/local/bin/helios-ctl"
AGENT_SERVICE_PATH="/etc/systemd/system/helios-guest-agent.service"
CHROMIUM_D_PATH="/etc/chromium.d/60-helios-gpu"
FIREFOX_POLICY_DIR="/etc/firefox/policies"
FIREFOX_POLICY_PATH="${FIREFOX_POLICY_DIR}/policies.json"
FIREFOX_POLICY_MARKER="${FIREFOX_POLICY_DIR}/.helios-managed"
BROWSER_POLICY_PATHS=(
  "/etc/chromium/policies/managed/helios-gpu.json"
  "/etc/chromium-browser/policies/managed/helios-gpu.json"
  "/etc/opt/chrome/policies/managed/helios-gpu.json"
  "/etc/brave/policies/managed/helios-gpu.json"
)
BROWSER_FLAG_FILES=(
  "chromium-flags.conf"
  "chrome-flags.conf"
  "brave-flags.conf"
)
KMS_USER_UNITS=(
  "org.gnome.Shell@.service"
  "org.gnome.Shell@wayland.service"
  "org.gnome.Shell@x11.service"
  "plasma-kwin_wayland.service"
  "plasma-kwin_x11.service"
)
KMS_SYS_UNITS=(
  "gdm.service"
  "gdm3.service"
  "sddm.service"
  "lightdm.service"
)

# Install a file atomically via a temporary sibling so replacing mmap'd shared libraries
# or running binaries on a live guest never triggers SIGBUS.
atomic_install() {
  local mode="$1" src="$2" dst="$3"
  local tmp="${dst}.helios-tmp.$$"
  install -m "${mode}" "${src}" "${tmp}"
  mv -f "${tmp}" "${dst}"
}

# Remove the Helios managed block from /etc/environment without touching any other lines.
strip_etc_environment_block() {
  local env_file="$1"
  [[ -f "${env_file}" ]] || return 0
  local tmp="${env_file}.helios-tmp.$$"
  awk '
    /^# BEGIN HELIOS GPU$/ { skip=1; next }
    /^# END HELIOS GPU$/   { skip=0; next }
    !skip { print }
  ' "${env_file}" > "${tmp}"
  chmod 0644 "${tmp}"
  mv -f "${tmp}" "${env_file}"
}

require_root_if_live() {
  if [[ -z "${DESTDIR}" && "$(id -u)" -ne 0 ]]; then
    echo "ERROR: root privileges required for live install (use sudo or set DESTDIR=...)" >&2
    exit 1
  fi
}

do_uninstall() {
  require_root_if_live
  echo "[helios] Uninstalling Helios Linux guest components (DESTDIR='${DESTDIR}')..."
  if [[ -z "${DESTDIR}" ]] && command -v systemctl >/dev/null 2>&1; then
    systemctl disable --now helios-guest-agent.service 2>/dev/null || true
  fi
  rm -f \
    "${DESTDIR}${LIB_DEST_PATH}" \
    "${DESTDIR}${CUDA_DEST_PATH}" \
    "${DESTDIR}${ICD_JSON_PATH}" \
    "${DESTDIR}${LEGACY_ICD_JSON_PATH}" \
    "${DESTDIR}${UDEV_RULE_PATH}" \
    "${DESTDIR}${ENV_D_PATH}" \
    "${DESTDIR}${LEGACY_ENV_D_PATH}" \
    "${DESTDIR}${PROFILE_PATH}" \
    "${DESTDIR}${LEGACY_PROFILE_PATH}" \
    "${DESTDIR}${XSESSION_D_PATH}" \
    "${DESTDIR}${GL_WRAPPER_PATH}" \
    "${DESTDIR}${AGENT_DEST_PATH}" \
    "${DESTDIR}${CTL_DEST_PATH}" \
    "${DESTDIR}${AGENT_SERVICE_PATH}" \
    "${DESTDIR}${CHROMIUM_D_PATH}"
  for p in "${BROWSER_POLICY_PATHS[@]}"; do
    rm -f "${DESTDIR}${p}"
  done
  if [[ -f "${DESTDIR}${FIREFOX_POLICY_MARKER}" ]]; then
    rm -f "${DESTDIR}${FIREFOX_POLICY_PATH}" "${DESTDIR}${FIREFOX_POLICY_MARKER}"
  fi
  for f in "${BROWSER_FLAG_FILES[@]}"; do
    if [[ -f "${DESTDIR}/etc/skel/.config/${f}" ]] && grep -q "HELIOS_GPU_MANAGED" "${DESTDIR}/etc/skel/.config/${f}" 2>/dev/null; then
      rm -f "${DESTDIR}/etc/skel/.config/${f}"
    fi
    if [[ -z "${DESTDIR}" ]]; then
      for uhome in /home/*; do
        if [[ -f "${uhome}/.config/${f}" ]] && grep -q "HELIOS_GPU_MANAGED" "${uhome}/.config/${f}" 2>/dev/null; then
          rm -f "${uhome}/.config/${f}"
        fi
      done
    fi
  done
  strip_etc_environment_block "${DESTDIR}${ETC_ENV_PATH}"
  if [[ -L "${DESTDIR}${LIB_DIR}/libcuda.so.1" ]] && [[ "$(readlink "${DESTDIR}${LIB_DIR}/libcuda.so.1")" == *"libhelios_cuda_icd.so" ]]; then
    rm -f "${DESTDIR}${LIB_DIR}/libcuda.so.1"
  fi
  if [[ -L "${DESTDIR}${LIB_DIR}/libcuda.so" ]] && [[ "$(readlink "${DESTDIR}${LIB_DIR}/libcuda.so")" == "libcuda.so.1" ]]; then
    rm -f "${DESTDIR}${LIB_DIR}/libcuda.so"
  fi
  for u in "${KMS_USER_UNITS[@]}"; do
    rm -f "${DESTDIR}/etc/systemd/user/${u}.d/10-helios-kms.conf"
  done
  for u in "${KMS_SYS_UNITS[@]}"; do
    rm -f "${DESTDIR}/etc/systemd/system/${u}.d/10-helios-kms.conf"
  done
  if [[ -z "${DESTDIR}" ]]; then
    if command -v modprobe >/dev/null 2>&1; then
      modprobe -r helios_shm 2>/dev/null || true
    fi
    if command -v dkms >/dev/null 2>&1; then
      dkms remove helios-shm/0.1.0 --all 2>/dev/null || true
    fi
  fi
  rm -rf "${DESTDIR}/usr/src/helios-shm-0.1.0"
  rm -f "${DESTDIR}/etc/modules-load.d/helios-shm.conf"
  if [[ -z "${DESTDIR}" ]] && command -v udevadm >/dev/null 2>&1; then
    udevadm control --reload-rules || true
  fi
  if [[ -z "${DESTDIR}" ]] && command -v ldconfig >/dev/null 2>&1; then
    ldconfig || true
  fi
  echo "[helios] Uninstall complete."
}

if [[ "${UNINSTALL}" -eq 1 ]]; then
  do_uninstall
  exit 0
fi

require_root_if_live

# Locate libhelios_vk_icd.so if not explicitly provided
if [[ -z "${LIB_SRC}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/bin/libhelios_vk_icd.so" \
    "${SCRIPT_DIR}/libhelios_vk_icd.so" \
    "${SCRIPT_DIR}/../../target/release/libhelios_vk_icd.so" \
    "${SCRIPT_DIR}/../../target/debug/libhelios_vk_icd.so"; do
    if [[ -f "${candidate}" ]]; then
      LIB_SRC="${candidate}"
      break
    fi
  done
fi

if [[ -z "${LIB_SRC}" || ! -f "${LIB_SRC}" ]]; then
  echo "ERROR: libhelios_vk_icd.so not found. Build with './helios/packaging/guest/build-linux-bundle.sh' or pass --lib <path>." >&2
  exit 1
fi

# Auto-detect optional helios-guest-agent binary for multi-process SHM queue brokering
if [[ -z "${AGENT_SRC}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/bin/helios-guest-agent" \
    "${SCRIPT_DIR}/helios-guest-agent" \
    "${SCRIPT_DIR}/../../target/release/helios-guest-agent" \
    "${SCRIPT_DIR}/../../target/debug/helios-guest-agent"; do
    if [[ -f "${candidate}" ]]; then
      AGENT_SRC="${candidate}"
      break
    fi
  done
fi

# Auto-detect optional helios-ctl CLI binary
if [[ -z "${CTL_SRC}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/bin/helios-ctl" \
    "${SCRIPT_DIR}/helios-ctl" \
    "${SCRIPT_DIR}/../../target/release/helios-ctl" \
    "${SCRIPT_DIR}/../../target/debug/helios-ctl"; do
    if [[ -f "${candidate}" ]]; then
      CTL_SRC="${candidate}"
      break
    fi
  done
fi

# Auto-detect optional libhelios_cuda_icd.so guest CUDA Driver API shim
if [[ -z "${CUDA_LIB_SRC}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/bin/libhelios_cuda_icd.so" \
    "${SCRIPT_DIR}/libhelios_cuda_icd.so" \
    "${SCRIPT_DIR}/../../target/release/libhelios_cuda_icd.so" \
    "${SCRIPT_DIR}/../../target/debug/libhelios_cuda_icd.so"; do
    if [[ -f "${candidate}" ]]; then
      CUDA_LIB_SRC="${candidate}"
      break
    fi
  done
fi

# Install lightweight runtime dependencies on live systems
if [[ "${NO_DEPS}" -eq 0 && -z "${DESTDIR}" ]]; then
  echo "[helios] Installing Vulkan loader & Mesa Zink runtime packages..."
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
      libvulkan1 libgl1-mesa-dri libglx-mesa0 libegl-mesa0 mesa-vulkan-drivers \
      vulkan-tools mesa-utils \
      libwayland-client0 libxcb1 libxcb-shm0 libx11-xcb1 || true
    # Best-effort DKMS + kernel headers so helios_shm.ko (/dev/helios-shm0 Write-Back BAR2)
    # builds automatically for full ~20 GB/s COHERENT_SHM throughput instead of uncached resource2.
    apt-get install -y -qq --no-install-recommends \
      dkms build-essential "linux-headers-$(uname -r)" 2>/dev/null || true
  elif command -v dnf >/dev/null 2>&1; then
    DNF_EXTRA_ARGS=()
    if dnf install --help 2>&1 | grep -q -- '--skip-unavailable'; then
      DNF_EXTRA_ARGS+=(--skip-unavailable)
    fi
    dnf install -y -q "${DNF_EXTRA_ARGS[@]}" \
      vulkan-loader mesa-dri-drivers mesa-vulkan-drivers vulkan-tools \
      libwayland-client libxcb libX11-xcb libX11 mesa-libGL mesa-libEGL glx-utils egl-utils || true
    # Best-effort DKMS + kernel-devel so helios_shm.ko (/dev/helios-shm0 Write-Back BAR2)
    # builds automatically on Fedora/RHEL for full ~20 GB/s COHERENT_SHM throughput.
    # Pin kernel-devel and kernel-devel-matched to the running kernel (and exclude kernel-core)
    # so dkms's `(kernel-devel-matched if kernel-core)` rich dependency never pulls a newer
    # partial kernel-core without kernel-modules (which would break display/vsock/9p on reboot).
    KVER="$(uname -r)"
    dnf install -y -q "${DNF_EXTRA_ARGS[@]}" --exclude=kernel-core \
      dkms gcc make elfutils-libelf-devel "kernel-devel-${KVER}" "kernel-devel-matched-${KVER}" 2>/dev/null || \
    dnf install -y -q "${DNF_EXTRA_ARGS[@]}" \
      dkms gcc make elfutils-libelf-devel kernel kernel-devel 2>/dev/null || true
  elif command -v pacman >/dev/null 2>&1; then
    pacman -S --noconfirm --needed \
      vulkan-icd-loader mesa vulkan-tools mesa-utils wayland libxcb libx11 || true
  else
    echo "[helios] WARN: unknown package manager; ensure libvulkan1 and Mesa Zink are installed."
  fi
fi

echo "[helios] Staging files into '${DESTDIR:-/}'..."
install -d -m 0755 \
  "${DESTDIR}${LIB_DIR}" \
  "${DESTDIR}${ICD_DIR}" \
  "${DESTDIR}/etc" \
  "${DESTDIR}/etc/udev/rules.d" \
  "${DESTDIR}/etc/environment.d" \
  "${DESTDIR}/etc/profile.d" \
  "${DESTDIR}/etc/X11/Xsession.d" \
  "${DESTDIR}/etc/chromium.d" \
  "${DESTDIR}${FIREFOX_POLICY_DIR}" \
  "${DESTDIR}/etc/skel/.config" \
  "${DESTDIR}/usr/local/bin" \
  "${DESTDIR}/etc/systemd/system"

# Atomic install avoids SIGBUS when upgrading a live mmap'd ICD library.
atomic_install 0755 "${LIB_SRC}" "${DESTDIR}${LIB_DEST_PATH}"

# Install optional guest CUDA Driver API shim (libcuda.so.1 -> libhelios_cuda_icd.so)
if [[ -n "${CUDA_LIB_SRC}" && -f "${CUDA_LIB_SRC}" ]]; then
  atomic_install 0755 "${CUDA_LIB_SRC}" "${DESTDIR}${CUDA_DEST_PATH}"
  # Only create libcuda.so.1 symlink if not already provided by a real VFIO NVIDIA driver
  if [[ ! -e "${DESTDIR}${LIB_DIR}/libcuda.so.1" || -L "${DESTDIR}${LIB_DIR}/libcuda.so.1" ]]; then
    ln -sf "${CUDA_DEST_PATH}" "${DESTDIR}${LIB_DIR}/libcuda.so.1"
    ln -sf "libcuda.so.1" "${DESTDIR}${LIB_DIR}/libcuda.so"
  fi
fi

# Canonical Vulkan 1.3 ICD manifest (remove any legacy unarch'd manifest so the loader
# never enumerates duplicate Helios physical devices).
rm -f "${DESTDIR}${LEGACY_ICD_JSON_PATH}"
cat >"${DESTDIR}${ICD_JSON_PATH}" <<EOF
{
  "file_format_version": "1.0.1",
  "ICD": {
    "library_path": "${LIB_DEST_PATH}",
    "api_version": "1.3.296",
    "is_portability_driver": false
  }
}
EOF
chmod 0644 "${DESTDIR}${ICD_JSON_PATH}"

# Non-root access to /dev/helios-shm0 (Write-Back kmod) and QEMU ivshmem-plain PCI BAR2 (1af4:1110)
cat >"${DESTDIR}${UDEV_RULE_PATH}" <<'EOF'
# Grant desktop users and sandboxed browser/app GPU processes read+write access to
# /dev/helios-shm0 (Write-Back kmod) and QEMU ivshmem-plain PCI BAR2 (1af4:1110) fallback
# so unprivileged apps can mmap Helios zero-copy SHM without sudo.
KERNEL=="helios-shm*", GROUP="video", MODE="0666", TAG+="uaccess"
KERNEL=="helios_shm*", GROUP="video", MODE="0666", TAG+="uaccess"
ACTION=="add|change", SUBSYSTEM=="pci", ATTR{vendor}=="0x1af4", ATTR{device}=="0x1110", \
  RUN+="/bin/chgrp video /sys$devpath/resource2", \
  RUN+="/bin/chmod 0666 /sys$devpath/resource2", \
  RUN+="/bin/sh -c 'if [ -e /sys$devpath/resource2_wc ]; then chgrp video /sys$devpath/resource2_wc && chmod 0666 /sys$devpath/resource2_wc; fi'"
EOF
chmod 0644 "${DESTDIR}${UDEV_RULE_PATH}"

# Pin Vulkan 1.3 discovery strictly to the Helios ICD (both VK_DRIVER_FILES for Vulkan
# Loader >= 1.3.204 and VK_ICD_FILENAMES for legacy loaders / Steam runtimes / browser probes).
# Excluding virtio_icd (VirGL Venus), dzn_icd, and lvp_icd (Lavapipe) prevents software
# fallback and avoids Lavapipe memfd crashes in restricted GPU sandboxes.
VK_DRIVERS_LINE="${ICD_JSON_PATH}"

# Remove legacy environment file names so only the canonical 60-helios-gpu files apply.
rm -f "${DESTDIR}${LEGACY_ENV_D_PATH}" "${DESTDIR}${LEGACY_PROFILE_PATH}"

# 1. Systemd user session environment (/etc/environment.d/60-helios-gpu.conf)
# Enables Vulkan 1.3 + Mesa Zink OpenGL 4.6 for Wayland/X11 desktop sessions and GUI apps
# while KMS display compositors (GNOME Shell / GDM / KWin / SDDM) are excluded via systemd
# drop-ins below so virtio-gpu 2D KMS scanout stays 100% stable.
{
  echo "VK_DRIVER_FILES=${VK_DRIVERS_LINE}"
  echo "VK_ICD_FILENAMES=${VK_DRIVERS_LINE}"
  echo "HELIOS_TRANSPORT=${TRANSPORT}"
  echo "HELIOS_PRESENT_MODE=${PRESENT_MODE}"
  # Expose Helios SHM broker socket inside Steam Linux Runtime / pressure-vessel sandboxes
  # so Steam UI (steamwebhelper) and Proton games use zero-copy COHERENT_SHM instead of AF_VSOCK.
  echo "PRESSURE_VESSEL_FILESYSTEMS_RW=/run/helios"
  # Native GTK4 Vulkan rendering directly on Helios (skips EGL swrast -> Zink double translation).
  echo "GSK_RENDERER=vulkan"
  if [[ "${ENABLE_GLOBAL_ZINK}" -eq 1 ]]; then
    # Use GALLIUM_DRIVER=zink + LIBGL_KOPPER_DRI2=1 WITHOUT MESA_LOADER_DRIVER_OVERRIDE=zink:
    # on Mesa 26.2+ with 2D-only virtio-gpu, omitting MESA_LOADER_DRIVER_OVERRIDE routes
    # GLX and all 6 EGL platforms (Wayland, X11, Surfaceless, GBM, Device) cleanly to
    # Kopper non-DRM Zink without failing zink_drm_create_screen(renderD128).
    echo "GALLIUM_DRIVER=zink"
    echo "MESA_GL_VERSION_OVERRIDE=4.6"
    echo "ZINK_DESCRIPTORS=lazy"
    echo "LIBGL_KOPPER_DRI2=1"
  fi
} >"${DESTDIR}${ENV_D_PATH}"
chmod 0644 "${DESTDIR}${ENV_D_PATH}"

# 2. PAM system-wide baseline (/etc/environment) so LightDM/SDDM/GDM/X11/SSH/non-systemd
# sessions inherit Helios Vulkan + Zink defaults cleanly without clobbering existing entries.
touch "${DESTDIR}${ETC_ENV_PATH}"
strip_etc_environment_block "${DESTDIR}${ETC_ENV_PATH}"
{
  echo "# BEGIN HELIOS GPU"
  echo "VK_DRIVER_FILES=${VK_DRIVERS_LINE}"
  echo "VK_ICD_FILENAMES=${VK_DRIVERS_LINE}"
  echo "HELIOS_TRANSPORT=${TRANSPORT}"
  echo "HELIOS_PRESENT_MODE=${PRESENT_MODE}"
  echo "PRESSURE_VESSEL_FILESYSTEMS_RW=/run/helios"
  echo "GSK_RENDERER=vulkan"
  if [[ "${ENABLE_GLOBAL_ZINK}" -eq 1 ]]; then
    echo "GALLIUM_DRIVER=zink"
    echo "MESA_GL_VERSION_OVERRIDE=4.6"
    echo "ZINK_DESCRIPTORS=lazy"
    echo "LIBGL_KOPPER_DRI2=1"
  fi
  echo "# END HELIOS GPU"
} >>"${DESTDIR}${ETC_ENV_PATH}"
chmod 0644 "${DESTDIR}${ETC_ENV_PATH}"

# Exclude KMS display managers & compositors from global Zink override so they scan out
# cleanly on virtio-gpu/kms_swrast while user apps launched in the session accelerate on Helios!
if [[ "${ENABLE_GLOBAL_ZINK}" -eq 1 ]]; then
  for u in "${KMS_USER_UNITS[@]}"; do
    install -d -m 0755 "${DESTDIR}/etc/systemd/user/${u}.d"
    cat >"${DESTDIR}/etc/systemd/user/${u}.d/10-helios-kms.conf" <<'EOF'
[Service]
# Keep KMS/GBM display compositor on native virtio-gpu/kms_swrast; user apps use Helios Zink/Vulkan.
UnsetEnvironment=MESA_LOADER_DRIVER_OVERRIDE GALLIUM_DRIVER GSK_RENDERER LIBGL_KOPPER_DRI2
EOF
    chmod 0644 "${DESTDIR}/etc/systemd/user/${u}.d/10-helios-kms.conf"
  done
  for u in "${KMS_SYS_UNITS[@]}"; do
    install -d -m 0755 "${DESTDIR}/etc/systemd/system/${u}.d"
    cat >"${DESTDIR}/etc/systemd/system/${u}.d/10-helios-kms.conf" <<'EOF'
[Service]
# Keep display manager KMS greeter on native virtio-gpu/kms_swrast.
UnsetEnvironment=MESA_LOADER_DRIVER_OVERRIDE GALLIUM_DRIVER GSK_RENDERER LIBGL_KOPPER_DRI2
EOF
    chmod 0644 "${DESTDIR}/etc/systemd/system/${u}.d/10-helios-kms.conf"
  done
fi

# 3. Login & interactive shell environment mirror (/etc/profile.d/helios-gpu.sh)
{
  echo "# Helios paravirtualized Vulkan 1.3 + Mesa Zink OpenGL 4.6 environment"
  echo "export VK_DRIVER_FILES=\"${VK_DRIVERS_LINE}\""
  echo "export VK_ICD_FILENAMES=\"${VK_DRIVERS_LINE}\""
  echo "export HELIOS_TRANSPORT=\"${TRANSPORT}\""
  echo "export HELIOS_PRESENT_MODE=\"${PRESENT_MODE}\""
  echo "export PRESSURE_VESSEL_FILESYSTEMS_RW=\"/run/helios\""
  echo "export GSK_RENDERER=\"vulkan\""
  if [[ "${ENABLE_GLOBAL_ZINK}" -eq 1 ]]; then
    echo "export GALLIUM_DRIVER=\"zink\""
    echo "export MESA_GL_VERSION_OVERRIDE=\"4.6\""
    echo "export ZINK_DESCRIPTORS=\"lazy\""
    echo "export LIBGL_KOPPER_DRI2=\"1\""
  fi
} >"${DESTDIR}${PROFILE_PATH}"
chmod 0644 "${DESTDIR}${PROFILE_PATH}"

# 4. X11 desktop session hook (/etc/X11/Xsession.d/60helios-gpu)
cp -f "${DESTDIR}${PROFILE_PATH}" "${DESTDIR}${XSESSION_D_PATH}"
chmod 0644 "${DESTDIR}${XSESSION_D_PATH}"

# 5. Browser hardware GPU defaults (Chromium, Google Chrome, Brave, Firefox) so WebGL2/WebGPU
# bypass virtual-GPU software blocklists and accelerate natively on Helios Vulkan/Zink.
for p in "${BROWSER_POLICY_PATHS[@]}"; do
  install -d -m 0755 "$(dirname "${DESTDIR}${p}")"
  cat >"${DESTDIR}${p}" <<'EOF'
{
  "HardwareAccelerationModeEnabled": true
}
EOF
  chmod 0644 "${DESTDIR}${p}"
done

cat >"${DESTDIR}${CHROMIUM_D_PATH}" <<'EOF'
# Infinibay Helios hardware Vulkan/WebGL2/WebGPU defaults for Debian/Ubuntu Chromium
export CHROMIUM_FLAGS="${CHROMIUM_FLAGS:-} --ignore-gpu-blocklist --use-gl=angle --use-angle=vulkan --enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE --enable-unsafe-webgpu"
EOF
chmod 0644 "${DESTDIR}${CHROMIUM_D_PATH}"

write_browser_flags_file() {
  local target_file="$1"
  cat >"${target_file}" <<'EOF'
# HELIOS_GPU_MANAGED
--ignore-gpu-blocklist
--use-gl=angle
--use-angle=vulkan
--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE
--enable-unsafe-webgpu
EOF
  chmod 0644 "${target_file}"
}

for f in "${BROWSER_FLAG_FILES[@]}"; do
  write_browser_flags_file "${DESTDIR}/etc/skel/.config/${f}"
done

# Firefox Enterprise Policy (works on Ubuntu Snap, Ubuntu DEB, Debian, Fedora RPM, and Arch).
# Only created if no custom org policy already exists (or if previously managed by Helios).
if [[ ! -f "${DESTDIR}${FIREFOX_POLICY_PATH}" || -f "${DESTDIR}${FIREFOX_POLICY_MARKER}" ]]; then
  cat >"${DESTDIR}${FIREFOX_POLICY_PATH}" <<'EOF'
{
  "policies": {
    "HardwareAcceleration": true,
    "Preferences": {
      "gfx.webrender.all": {
        "Value": true,
        "Status": "default"
      },
      "webgl.force-enabled": {
        "Value": true,
        "Status": "default"
      },
      "dom.webgpu.enabled": {
        "Value": true,
        "Status": "default"
      },
      "layers.acceleration.force-enabled": {
        "Value": true,
        "Status": "default"
      }
    }
  }
}
EOF
  chmod 0644 "${DESTDIR}${FIREFOX_POLICY_PATH}"
  touch "${DESTDIR}${FIREFOX_POLICY_MARKER}"
  chmod 0644 "${DESTDIR}${FIREFOX_POLICY_MARKER}"
fi

# Per-app Mesa Zink OpenGL 4.6 wrapper (/usr/local/bin/helios-gl)
cat >"${DESTDIR}${GL_WRAPPER_PATH}" <<EOF
#!/usr/bin/env bash
# Launch an OpenGL application accelerated by Helios Vulkan 1.3 via Mesa Zink (Kopper).
unset MESA_LOADER_DRIVER_OVERRIDE
export VK_DRIVER_FILES="${VK_DRIVERS_LINE}"
export VK_ICD_FILENAMES="${VK_DRIVERS_LINE}"
export GALLIUM_DRIVER=zink
export MESA_GL_VERSION_OVERRIDE=4.6
export ZINK_DESCRIPTORS=lazy
export LIBGL_KOPPER_DRI2=1
exec "\$@"
EOF
chmod 0755 "${DESTDIR}${GL_WRAPPER_PATH}"

# Optional helios-ctl CLI binary
if [[ -n "${CTL_SRC}" && -f "${CTL_SRC}" ]]; then
  atomic_install 0755 "${CTL_SRC}" "${DESTDIR}${CTL_DEST_PATH}"
fi

# Optional helios-guest-agent multi-process SHM queue/slab lease broker
if [[ -n "${AGENT_SRC}" && -f "${AGENT_SRC}" ]]; then
  atomic_install 0755 "${AGENT_SRC}" "${DESTDIR}${AGENT_DEST_PATH}"
  cat >"${DESTDIR}${AGENT_SERVICE_PATH}" <<EOF
[Unit]
Description=Helios Multi-Process GPU SHM Lease Broker
After=local-fs.target systemd-modules-load.service systemd-udev-settle.service
Before=display-manager.service graphical.target

[Service]
Type=simple
ExecStart=${AGENT_DEST_PATH} --socket /run/helios/guest-broker.sock
RuntimeDirectory=helios
RuntimeDirectoryMode=0755
Restart=always
RestartSec=1

[Install]
WantedBy=multi-user.target
EOF
  chmod 0644 "${DESTDIR}${AGENT_SERVICE_PATH}"
fi

if [[ -z "${DESTDIR}" ]]; then
  # Optional Write-Back PCI BAR2 DKMS driver (/dev/helios-shm0) for full ~18 GB/s host-coherent SHM
  KMOD_SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/helios-shm-kmod"
  if [[ -d "${KMOD_SRC_DIR}" ]] && command -v dkms >/dev/null 2>&1; then
    rm -rf /usr/src/helios-shm-0.1.0
    cp -r "${KMOD_SRC_DIR}" /usr/src/helios-shm-0.1.0
    dkms remove helios-shm/0.1.0 --all 2>/dev/null || true
    if dkms add -m helios-shm -v 0.1.0 && dkms build -m helios-shm -v 0.1.0 && dkms install -m helios-shm -v 0.1.0; then
      dkms autoinstall 2>/dev/null || true
      install -d -m 0755 /etc/modules-load.d
      echo "helios_shm" >/etc/modules-load.d/helios-shm.conf
      modprobe helios_shm 2>/dev/null || true
    fi
  fi
  if command -v udevadm >/dev/null 2>&1; then
    udevadm control --reload-rules || true
    udevadm trigger --subsystem-match=misc --sysname-match='helios-shm*' 2>/dev/null || true
    udevadm trigger --subsystem-match=pci --attr-match=vendor=0x1af4 --attr-match=device=0x1110 || true
    udevadm settle --timeout=5 2>/dev/null || true
  fi
  # Add target user and any existing local desktop users (UID 1000..59999) to video/render
  # and seed default browser flags if not already customized.
  USERS_TO_CONFIGURE=()
  if [[ -n "${TARGET_USER}" ]] && id "${TARGET_USER}" >/dev/null 2>&1; then
    USERS_TO_CONFIGURE+=("${TARGET_USER}")
  fi
  while IFS=: read -r uname _ uid _ _ uhome _; do
    if [[ "${uid}" -ge 1000 && "${uid}" -lt 60000 && -d "${uhome}" ]]; then
      local_dup=0
      for existing in "${USERS_TO_CONFIGURE[@]:-}"; do
        [[ "${existing}" == "${uname}" ]] && local_dup=1 && break
      done
      [[ "${local_dup}" -eq 0 ]] && USERS_TO_CONFIGURE+=("${uname}")
    fi
  done </etc/passwd
  for u in "${USERS_TO_CONFIGURE[@]:-}"; do
    [[ -n "${u}" ]] || continue
    usermod -aG video "${u}" 2>/dev/null || true
    if getent group render >/dev/null 2>&1; then
      usermod -aG render "${u}" 2>/dev/null || true
    fi
    uhome="$(getent passwd "${u}" | cut -d: -f6)"
    if [[ -n "${uhome}" && -d "${uhome}" ]]; then
      install -d -m 0755 "${uhome}/.config"
      chown "${u}:${u}" "${uhome}/.config" 2>/dev/null || true
      for f in "${BROWSER_FLAG_FILES[@]}"; do
        if [[ ! -f "${uhome}/.config/${f}" ]]; then
          write_browser_flags_file "${uhome}/.config/${f}"
          chown "${u}:${u}" "${uhome}/.config/${f}" 2>/dev/null || true
        fi
      done
    fi
  done
  if command -v ldconfig >/dev/null 2>&1; then
    ldconfig || true
  fi
  # Ensure SELinux contexts are valid on enforcing systems (Fedora/RHEL) so
  # systemd (init_t) and user processes can execute/dlopen installed binaries.
  if command -v restorecon >/dev/null 2>&1; then
    restorecon -RF \
      "${LIB_DEST_PATH}" \
      "${ICD_JSON_PATH}" \
      "${UDEV_RULE_PATH}" \
      "${ETC_ENV_PATH}" \
      "${ENV_D_PATH}" \
      "${PROFILE_PATH}" \
      "${XSESSION_D_PATH}" \
      "${GL_WRAPPER_PATH}" \
      "${CHROMIUM_D_PATH}" \
      "${FIREFOX_POLICY_DIR}" \
      /etc/systemd/user \
      /etc/systemd/system \
      2>/dev/null || true
    [[ -f "${CUDA_DEST_PATH}" ]] && restorecon -RF "${CUDA_DEST_PATH}" "${LIB_DIR}/libcuda.so.1" "${LIB_DIR}/libcuda.so" 2>/dev/null || true
    [[ -f "${AGENT_DEST_PATH}" ]] && restorecon -RF "${AGENT_DEST_PATH}" 2>/dev/null || true
    [[ -f "${CTL_DEST_PATH}" ]] && restorecon -RF "${CTL_DEST_PATH}" 2>/dev/null || true
    [[ -f "${AGENT_SERVICE_PATH}" ]] && restorecon -RF "${AGENT_SERVICE_PATH}" 2>/dev/null || true
  fi
  if [[ -f "${AGENT_SERVICE_PATH}" ]] && command -v systemctl >/dev/null 2>&1; then
    systemctl enable helios-guest-agent.service || true
    if [[ -d /run/systemd/system ]]; then
      systemctl daemon-reload || true
      systemctl restart helios-guest-agent.service || true
    fi
  fi
  # Verify Mesa Zink driver presence for operator visibility
  ZINK_SO="$(find /usr/lib /usr/lib64 -name 'zink_dri.so' 2>/dev/null | head -n 1 || true)"
  if [[ -n "${ZINK_SO}" ]]; then
    echo "[helios] Verified Mesa Zink driver: ${ZINK_SO}"
  else
    echo "[helios] WARN: zink_dri.so not found; install Mesa DRI drivers for OpenGL 4.6 via Zink."
  fi
fi

echo "[helios] Installed:"
echo "  ICD library : ${DESTDIR}${LIB_DEST_PATH}"
if [[ -n "${CUDA_LIB_SRC}" && -f "${CUDA_LIB_SRC}" ]]; then
  echo "  CUDA shim   : ${DESTDIR}${CUDA_DEST_PATH} (symlinked as ${LIB_DIR}/libcuda.so.1)"
fi
echo "  ICD manifest: ${DESTDIR}${ICD_JSON_PATH}"
echo "  GL wrapper  : ${DESTDIR}${GL_WRAPPER_PATH}"
if [[ -n "${CTL_SRC}" && -f "${CTL_SRC}" ]]; then
  echo "  CLI tool    : ${DESTDIR}${CTL_DEST_PATH}"
fi
if [[ -n "${AGENT_SRC}" && -f "${AGENT_SRC}" ]]; then
  echo "  Broker agent: ${DESTDIR}${AGENT_DEST_PATH}"
  echo "  Systemd unit: ${DESTDIR}${AGENT_SERVICE_PATH}"
fi
echo "  udev rule   : ${DESTDIR}${UDEV_RULE_PATH}"
echo "  system env  : ${DESTDIR}${ETC_ENV_PATH} (managed block)"
echo "  systemd env : ${DESTDIR}${ENV_D_PATH}"
echo "  profile     : ${DESTDIR}${PROFILE_PATH}"
echo "  Xsession    : ${DESTDIR}${XSESSION_D_PATH}"
echo "[helios] Done."

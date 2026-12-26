#include "dxmt_device.hpp"
#include "config/config.hpp"
#include "dxmt_command_queue.hpp"
#include "Metal.hpp"
#include "util_env.hpp"
#include <atomic>

namespace dxmt {

class DeviceImpl : public Device {
public:
  virtual WMT::Device
  device() override {
    return device_;
  };
  virtual CommandQueue &
  queue() override {
    return cmd_queue_;
  };

  virtual WMTMetalVersion metalVersion() override {
    return metal_version_;
  };

  virtual uint64_t maxObjectThreadgroups() final {
    return max_object_threadgroups_;
  };

  static bool
  initPersistentPipelineArchive() {
    if (env::getEnvVar("MADEIRA_DXMT_PSO_ARCHIVE") == "0")
      return false;
    struct madeira_ctl_args a = {};
    a.op = 42;
    MadeiraCtl(&a);
    if (a.ret) {
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true, std::memory_order_relaxed))
        Logger::info("[dxmt-archive] persistent pipeline archive active via MadeiraCtl op 42");
    }
    return a.ret != 0;
  }

  DeviceImpl(const DEVICE_DESC &desc) :
      device_(desc.device),
      archive_active_(initPersistentPipelineArchive()),
      cmd_queue_(device_) {
    uint64_t macos_major_version = 0, macos_minor_version = 0;
    int version_conf = Config::getInstance().getOption<int>("dxmt.shaderMetalVersion", 0);
    switch (version_conf) {
    case WMTMetal310:
    case WMTMetal320:
      metal_version_ = (WMTMetalVersion)version_conf;
      break;
    default:
      metal_version_ = WMTMetalVersionMax;
      break;
    }
    WMTGetOSVersion(&macos_major_version, &macos_minor_version, nullptr);
    if (macos_major_version >= 15) {
      metal_version_ = std::min(WMTMetal320, metal_version_);
    } else {
      metal_version_ = std::min(WMTMetal310, metal_version_);
    }
    if (!device_.supportsFamily(WMTGPUFamilyApple7)) {
      WARN("Experimental non-Apple GPU support");
      metal_version_ = WMTMetal310; // Metal 3.2 features we need are basically not available
      max_object_threadgroups_ = 1024;
      // macOS 26 bug: setShouldMaximizeConcurrentCompilation crashes on AMDGPU
      if (!(macos_major_version >= 16 && macos_major_version <= 26 && macos_minor_version < 2))
        device_.setShouldMaximizeConcurrentCompilation(true);
    } else {
      max_object_threadgroups_ = -1ull;
      device_.setShouldMaximizeConcurrentCompilation(true);
    }
  }

  ~DeviceImpl() override {
    if (archive_active_) {
      struct madeira_ctl_args a = {};
      a.op = 41;
      MadeiraCtl(&a);
    }
  }

private:
  WMT::Reference<WMT::Device> device_;
  bool archive_active_ = false;
  CommandQueue cmd_queue_;
  WMTMetalVersion metal_version_;
  uint64_t max_object_threadgroups_;
};

std::unique_ptr<Device>
CreateDXMTDevice(const DEVICE_DESC &desc) {
  return std::make_unique<DeviceImpl>(desc);
};

} // namespace dxmt

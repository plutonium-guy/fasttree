// Shared shim pieces: the last-error string and engine version reporting.
#include "ft_api.h"

#include <xgboost/c_api.h>

#include <string>

#ifndef FT_LIGHTGBM_VERSION
#error "FT_LIGHTGBM_VERSION must be defined by the build (read from LightGBM's VERSION.txt)"
#endif

namespace {

std::string g_last_error;

void SetError(std::string msg) { g_last_error = std::move(msg); }

const char* XGBoostVersionString() {
  static const std::string version = [] {
    int major = 0, minor = 0, patch = 0;
    XGBoostVersion(&major, &minor, &patch);
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
  }();
  return version.c_str();
}

}  // namespace

extern "C" {

const char* ft_last_error(void) { return g_last_error.c_str(); }

const char* ft_engine_version(int engine) {
  switch (engine) {
    case FT_XGBOOST:
      return XGBoostVersionString();
    case FT_LIGHTGBM:
      // LightGBM's C API has no version call and no version header; the build
      // passes the contents of the submodule's VERSION.txt.
      return FT_LIGHTGBM_VERSION;
    default:
      SetError("unknown engine " + std::to_string(engine));
      return nullptr;
  }
}

}  // extern "C"

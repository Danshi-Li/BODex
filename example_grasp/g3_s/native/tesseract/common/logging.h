#pragma once
namespace spdlog::level {enum flags{debug,info};}
namespace tesseract::common {inline bool isLogLevelEnabled(spdlog::level::flags){return false;}}
#define TESSERACT_LOG_DEBUG(...) ((void)0)
#define TESSERACT_LOG_INFO(...) ((void)0)
#define TESSERACT_LOG_WARN(...) ((void)0)
#define TESSERACT_LOG_ERROR(...) ((void)0)

#pragma once
#include <cmath>
#include <algorithm>
namespace tesseract::common {
inline bool almostEqualRelativeAndAbs(double a, double b, double eps){
 return std::abs(a-b)<=eps*std::max({1.,std::abs(a),std::abs(b)});
}
}

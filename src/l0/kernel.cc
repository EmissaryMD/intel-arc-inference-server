#include "l0/kernel.h"
#include "l0/module.h"

#include <stdexcept>

namespace l0 {
Kernel::Kernel(Module& m, const char* name) : name_(name), binary_(m.name()) {
  ze_kernel_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  d.pKernelName = name;
  ZE_CHECK(zeKernelCreate(m.handle(), &d, &k_));
}
void Kernel::own_group_size() {
  if (own_group_) return;
  ze_kernel_properties_t p{};
  p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  ZE_CHECK(zeKernelGetProperties(k_, &p));
  if (p.requiredGroupSizeX == 0) throw std::runtime_error(binary_ + ":" + name_ + " requires no work-group size");
  group_size(p.requiredGroupSizeX, p.requiredGroupSizeY, p.requiredGroupSizeZ);
  own_group_ = true;
}
Kernel::~Kernel() {
  if (k_) zeKernelDestroy(k_);
}
}  // namespace l0

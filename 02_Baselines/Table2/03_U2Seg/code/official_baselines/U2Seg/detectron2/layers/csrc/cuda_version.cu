                                                   

#include <cuda_runtime_api.h>

namespace detectron2 {
int get_cudart_version() {
                                                  
                                                         
#if !defined(__HIP_PLATFORM_HCC__)
  return CUDART_VERSION;
#else
  int version = 0;

#if HIP_VERSION_MAJOR != 0
                                                                     
                       

  version = HIP_VERSION_MINOR;
  version += (HIP_VERSION_MAJOR * 100);
#else
  hipRuntimeGetVersion(&version);
#endif
  return version;
#endif
}
}                        

// link-time stub only; runtime never loaded (device kit provides real libOpenCL)
void clBuildProgram(void){}
void clCreateBuffer(void){}
void clCreateBufferWithProperties(void){}
void clCreateCommandQueue(void){}
void clCreateContext(void){}
void clCreateImage(void){}
void clCreateKernel(void){}
void clCreateProgramWithBinary(void){}
void clCreateProgramWithSource(void){}
void clCreateSubBuffer(void){}
void clEnqueueBarrierWithWaitList(void){}
void clEnqueueCopyBuffer(void){}
void clEnqueueFillBuffer(void){}
void clEnqueueMapBuffer(void){}
void clEnqueueMarkerWithWaitList(void){}
void clEnqueueNDRangeKernel(void){}
void clEnqueueReadBuffer(void){}
void clEnqueueSVMMemcpy(void){}
// [R6 2026-12-17] perm/moe_sort 基建新引用（SVM + SetKernelArg，链接期空壳）
void clEnqueueSVMMap(void){}
void clEnqueueSVMUnmap(void){}
void clSetKernelArg(void){}
void clSVMAlloc(void){}
void clSVMFree(void){}
void clEnqueueUnmapMemObject(void){}
void clEnqueueWriteBuffer(void){}
void clFinish(void){}
void clFlush(void){}
void clGetDeviceIDs(void){}
void clGetDeviceInfo(void){}
void clGetEventProfilingInfo(void){}
void clGetKernelInfo(void){}
void clGetKernelSubGroupInfo(void){}
void clGetKernelWorkGroupInfo(void){}
void clGetMemObjectInfo(void){}
void clGetPlatformIDs(void){}
void clGetPlatformInfo(void){}
void clGetProgramBuildInfo(void){}
void clGetProgramInfo(void){}
void clReleaseEvent(void){}
void clReleaseKernel(void){}
void clReleaseMemObject(void){}
void clReleaseProgram(void){}
// [M0 2026-12-23] 内核行价线：现树 ggml-opencl 引用 clRetainMemObject（②句柄续命同款），
// 极简 stub 缺符号链接失败——照 clReleaseMemObject 样式补空壳（runtime 由设备 kit 提供真件）。
void clRetainMemObject(void){}
void clWaitForEvents(void){}

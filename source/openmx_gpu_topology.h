#ifndef OPENMX_GPU_TOPOLOGY_H
#define OPENMX_GPU_TOPOLOGY_H

#include "openmx_gpu_collective.h"
#include "openmx_mgpu_runtime.h"

/* Ordinals are process-local under CUDA_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES.
   The first matching node rank is a collision-free MPI colour, including
   when two distinct MIG instances have the same PCI address. */
static inline int openmx_gpu_node_color(MPI_Comm node, int ordinal)
{
    OpenMXGpuIdentity id={0};
    id.active=ordinal!=MPI_UNDEFINED;
#if !OPENMX_GPU_HOST
    if (id.active && ordinal>=0) {
        if (!openmx_gpu_physical_uuid(ordinal,id.uuid))
            for (int i=0;i<16;i++) id.uuid[i]=0;
        if (OpenMXGpuDeviceGetPCIBusId(id.pci,sizeof(id.pci),ordinal)!=OPENMX_GPU_SUCCESS)
            id.pci[0]=0;
    }
#endif
    return openmx_gpu_identity_color(node,&id);
}

static inline MPI_Comm openmx_gpu_device_group(MPI_Comm node, int ordinal, int key)
{
    MPI_Comm group=MPI_COMM_NULL;
    MPI_Comm_split(node,openmx_gpu_node_color(node,ordinal),key,&group);
    return group;
}

/* Exclude no rank from shared admission on a failed local SDK query. */
static inline MPI_Comm openmx_gpu_bound_group(MPI_Comm comm)
{
    MPI_Comm node;
    int device=-1;
    MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&node);
#if !OPENMX_GPU_HOST
    if (OpenMXGpuGetDevice(&device)!=OPENMX_GPU_SUCCESS) device=-1;
#endif
    MPI_Comm group=openmx_gpu_device_group(node,device,0);
    MPI_Comm_free(&node);
    return group;
}
#endif

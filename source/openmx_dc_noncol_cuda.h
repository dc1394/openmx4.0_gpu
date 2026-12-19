/* Private to Divide_Conquer.c. The PAO matrices have a one-based padded
   row-major layout. The cuSOLVER boundary is a packed column-major matrix.
   Keep the original inputs intact until the solve succeeds so LAPACK can
   retry the same atom. */
#ifndef OPENMX_DC_NONCOL_CUDA_H
#define OPENMX_DC_NONCOL_CUDA_H

static int DCNonCol_OpenACC(int n, const double *t, const dcomplex *h, dcomplex *c,
                            dcomplex *packed, double *ko)
{
    const int dim = 2*n;
    const size_t ld = (size_t)dim+3, ldt = (size_t)n+2;
    int info;

#pragma acc data copyin(t[0:ldt*ldt], h[0:ld*ld]) create(c[0:ld*ld], packed[0:(size_t)dim*dim], ko[0:dim+1])
    {
        /* C holds (H T)^T. Columns of the transformed basis alternate spin. */
#pragma acc parallel loop gang collapse(2)
        for (int col=0; col<dim; ++col) {
            for (int row=0; row<dim; ++row) {
                const size_t offset = (row+1)*ld + 1 + (col%2)*n;
                double re=0.0, im=0.0;
#pragma acc loop vector reduction(+:re,im)
                for (int k=0; k<n; ++k) {
                    double x = t[(k+1)*ldt+1+col/2];
                    re += h[offset+k].r * x;
                    im += h[offset+k].i * x;
                }
                c[(col+1)*ld+row+1].r = re;
                c[(col+1)*ld+row+1].i = im;
            }
        }

        /* Write T^T H T directly in cuSOLVER order. A row-major copy would
           diagonalize its complex conjugate and change the spin density. */
#pragma acc parallel loop gang collapse(2)
        for (int col=0; col<dim; ++col) {
            for (int row=0; row<dim; ++row) {
                const size_t offset = (col+1)*ld + 1 + (row%2)*n;
                double re=0.0, im=0.0;
#pragma acc loop vector reduction(+:re,im)
                for (int k=0; k<n; ++k) {
                    double x = t[(k+1)*ldt+1+row/2];
                    re += x * c[offset+k].r;
                    im += x * c[offset+k].i;
                }
                packed[(size_t)col*dim+row].r = re;
                packed[(size_t)col*dim+row].i = im;
            }
        }

        info = gpusolver_Syevdx_Complex_openacc_cached(packed,ko+1,dim,dim);
        if (!info) {
            /* cuSOLVER returns eigenvectors in columns. Expand both spin
               components directly into the native PAO row layout. */
#pragma acc parallel loop gang collapse(2)
            for (int row=0; row<dim; ++row) {
                for (int col=0; col<dim; ++col) {
                    const size_t offset = (size_t)col*dim + row/n;
                    double re=0.0, im=0.0;
#pragma acc loop vector reduction(+:re,im)
                    for (int k=0; k<n; ++k) {
                        double x = t[(row%n+1)*ldt+1+k];
                        re += x * packed[offset+2*k].r;
                        im += x * packed[offset+2*k].i;
                    }
                    c[(row+1)*ld+col+1].r = re;
                    c[(row+1)*ld+col+1].i = im;
                }
            }
#pragma acc update self(c[0:ld*ld], ko[1:dim])
        }
    }
    return info;
}

#endif

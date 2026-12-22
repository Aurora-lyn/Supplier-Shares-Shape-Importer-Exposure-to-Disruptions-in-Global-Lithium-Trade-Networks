/* Optional accelerator. Identical to the Python proposal loop, no random generator here.
   Proposals select two edges (or, for a triangle reversal, three nodes).
   Invalid proposals leave the support unchanged and count as one attempt. */
#include <stdint.h>
#ifdef _WIN32
__declspec(dllexport)
#endif
int switches(int n,int steps,int32_t *pos,int32_t *I,int32_t *J,
             const int32_t *p,const int32_t *q,const int32_t *tri,int nt) {
    int acc=0,t=0;
    for(int k=0;k<steps;k++){
        int a=p[k], b=q[k], i=I[a],j=J[a],u=I[b],v=J[b];
        if (i!=v && u!=j && pos[i*n+v]<0 && pos[u*n+j]<0){
            pos[i*n+j]=pos[u*n+v]=-1;
            pos[i*n+v]=a;pos[u*n+j]=b;J[a]=v;J[b]=j;acc++;
        }
        if((k+1)%20==0 && t<nt) {
            int x=tri[3*t],y=tri[3*t+1],z=tri[3*t+2];t++;
            int a1=pos[x*n+y],a2=pos[y*n+z],a3=pos[z*n+x];
            if(a1>=0 && a2>=0 && a3>=0 && pos[x*n+z]<0 && pos[y*n+x]<0 && pos[z*n+y]<0){
                pos[x*n+y]=pos[y*n+z]=pos[z*n+x]=-1;
                pos[x*n+z]=a1;pos[y*n+x]=a2;pos[z*n+y]=a3;
                J[a1]=z;J[a2]=x;J[a3]=y;
            }
        }
    }
    return acc;
}

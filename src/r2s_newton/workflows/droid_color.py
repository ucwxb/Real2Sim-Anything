"""Measure the visible red silhouette of the annotated bell pepper in both DROID exterior views."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import droid


def red_component(image, annotation):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    height,width=hsv.shape[:2]
    expected=np.asarray(annotation)*[width,height]
    red=((hsv[:,:,0]<=11)|(hsv[:,:,0]>=171)) & (hsv[:,:,1]>85) & (hsv[:,:,2]>65)
    count,_,stats,centers=cv2.connectedComponentsWithStats(red.astype("uint8"))
    candidates=[i for i in range(1,count) if 15<=stats[i,4]<700
                and np.linalg.norm(centers[i]-expected)<12]
    if not candidates:
        return None
    index=min(candidates,key=lambda i:np.linalg.norm(centers[i]-expected))
    return (centers[index]/[width,height]).tolist(),int(stats[index,4])


def pepper_evidence(root, source, output, truth, measured, real_fits, simulated_fits):
    body="red_bell_pepper"
    views=droid.VIEWS[:2]
    if not any(r["body"]==body for r in truth):
        return None
    if any("K" not in fit.get(v,{}) for fit in (real_fits,simulated_fits) for v in views):
        return None
    rows=[]
    for label,fits in (("source",real_fits),("simulated",simulated_fits)):
        caps={v:cv2.VideoCapture(str(source["videos"][v] if label=="source" else output/(v+".mp4"))) for v in views}
        try:
            for row,observation in zip(truth,measured,strict=True):
                if row["body"]!=body:
                    continue
                annotated=({o["view"]:o["center"] for o in row["observations"]} if label=="source"
                           else {v:o["center"] for v,o in observation["views"].items()})
                components={}
                for v,cap in caps.items():
                    if annotated.get(v) is None:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES,row["frame"])
                    ok,img=cap.read()
                    if ok and (component:=red_component(img,annotated[v])) is not None:
                        components[v]=component
                if len(components)!=len(views):
                    continue
                centers=[dict(view=v,center=components[v][0]) for v in views]
                points=droid.stereo_landmarks(root,source,[dict(row,observations=centers)],fits)
                if not points or points[0]["max_reprojection_diagonals"]>.012:
                    continue
                xyz=np.array(points[0]["silhouette_xyz_m"])
                diameters={}
                for v in views:
                    rig=fits[v]
                    orient=Rotation.from_quat(np.roll(rig["quat"],-1))
                    depth=-orient.inv().apply(xyz-rig["pos"])[2]
                    diameters[v]=round(float(2*np.sqrt(components[v][1]/np.pi)*depth/rig["K"][0][0]),4)
                rows.append(dict(recording=label,**points[0],projected_red_area_equivalent_diameter_m=diameters))
        finally:
            for cap in caps.values():
                cap.release()
    return dict(rows=rows,interpretation="Visible colored area per exterior view. Occlusion, stem and pose affect apparent diameter. Compare pre-contact and settled views before resizing.")

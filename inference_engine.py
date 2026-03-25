import sys, json, time, os, cv2, glob, pickle, warnings, datetime, math
import numpy as np
from ultralytics import YOLO

try:
    from sort import Sort
except ImportError:
    print("PY-LOG: SORT module missing. Download 'sort.py' to your ml_services folder.", file=sys.stderr)
    sys.exit(1)

warnings.filterwarnings("ignore")

# --- SYSTEM PARAMETERS ---
C_i, G_min, G_max_peak, BETA, ALPHA, R_min, FAIRNESS_TIMER = 25.0, 10.0, 55.0, 50.0, 0.4, 8.0, 90.0
K_THRESHOLD, MAX_HOURLY_VOL, CONF_LEVEL = 3, 6000.0, 0.35
JITTER_THRESHOLD = 4.0
SMOOTHING_FACTOR = 0.6  
LANE_MAP = {"lane1": 0, "lane2": 1, "lane3": 2, "lane4": 3}

def get_latest_video(v_dir, lid):
    files = glob.glob(os.path.join(v_dir, f"{lid}*.mp4"))
    return max(files, key=os.path.getmtime) if files else None

def calc_green(N_i, p_rho, is_emv):
    rho_i = min(1.0, N_i / C_i) 
    if is_emv: return 55.0 if rho_i >= 0.5 else 30.0
    return min(G_min + (BETA * ((ALPHA * rho_i) + ((1.0 - ALPHA) * p_rho))), G_max_peak)

def calc_centroid(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

def main():
    bd = os.path.dirname(os.path.abspath(__file__))
    t_model, a_model = YOLO('yolov8n.pt'), YOLO(os.path.join(bd, 'weights', 'best.pt'))
    
    try:
        with open(os.path.join(bd, 'weights', 'predictor.pkl'), 'rb') as f:
            pred = pickle.load(f)
    except Exception: pred = None

    v_dir = os.path.normpath(os.path.join(bd, "../backend/uploads/"))
    caps, curr_files, finished = {}, {}, [False] * 4
    tot_veh, emv_cnts, emv_buf, p_rho = [0]*4, [0]*4, [0]*4, [0.0]*4
    cls_mat = {c: [0]*4 for c in ["car", "motorcycle", "bus", "truck"]}
    
    trackers = [Sort(max_age=20, min_hits=3, iou_threshold=0.3) for _ in range(4)]
    stable_boxes = [{} for _ in range(4)]
    unique_vehicles = [set() for _ in range(4)]
    
    act_lane, last_sw, start_t, last_rec = 0, time.time(), time.time(), 0

    # --- SIMULATION SYNC CACHE ---
    # This records the exact density and boxes right before the video pauses
    cached_boxes = [[] for _ in range(4)]
    cached_dens = [0] * 4
    frames_read = [0] * 4  

    while not all(finished):
        dens, boxes = [0] * 4, [[] for _ in range(4)]

        # --- 1. PERCEPTION & TRACKING ---
        for lid, idx in LANE_MAP.items():
            if finished[idx]: continue

            # If the light is RED, stop reading frames to match React's paused video.
            # Serve the cached density so the boxes stay perfectly frozen.
            if frames_read[idx] > 5 and act_lane != idx:
                dens[idx] = cached_dens[idx]
                boxes[idx] = list(cached_boxes[idx])
                continue

            vp = get_latest_video(v_dir, lid)
            if vp != curr_files.get(lid):
                caps[lid], curr_files[lid] = cv2.VideoCapture(vp), vp

            ret, frame = caps[lid].read() if caps.get(lid) else (False, None)
            if not ret: 
                finished[idx] = True; continue

            frames_read[idx] += 1
            h, w = frame.shape[:2]
            
            t_res = t_model(frame, stream=True, verbose=False, conf=CONF_LEVEL, classes=[2,3,5,7])
            detections = np.empty((0, 5))
            det_labels = {} 

            for r in t_res:
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
                    cls_name = t_model.names[int(b.cls[0].item())]
                    detections = np.vstack((detections, np.array([x1, y1, x2, y2, b.conf[0].item()])))
                    det_labels[(int(x1), int(y1))] = cls_name 

            tracked_objects = trackers[idx].update(detections)
            dens[idx] = len(tracked_objects)

            for track in tracked_objects:
                x1, y1, x2, y2, trk_id = track
                trk_id = int(trk_id)
                curr_box = (x1, y1, x2, y2)
                cx, cy = calc_centroid(curr_box)
                
                c_name = "car"
                for (dx, dy), label in det_labels.items():
                    if abs(dx - x1) < 25 and abs(dy - y1) < 25: c_name = label; break
                
                if trk_id in stable_boxes[idx]:
                    px1, py1, px2, py2 = stable_boxes[idx][trk_id]
                    x1 = (SMOOTHING_FACTOR * x1) + ((1.0 - SMOOTHING_FACTOR) * px1)
                    y1 = (SMOOTHING_FACTOR * y1) + ((1.0 - SMOOTHING_FACTOR) * py1)
                    x2 = (SMOOTHING_FACTOR * x2) + ((1.0 - SMOOTHING_FACTOR) * px2)
                    y2 = (SMOOTHING_FACTOR * y2) + ((1.0 - SMOOTHING_FACTOR) * py2)
                    stable_boxes[idx][trk_id] = (x1, y1, x2, y2)
                else:
                    stable_boxes[idx][trk_id] = curr_box

                if trk_id not in unique_vehicles[idx]:
                    unique_vehicles[idx].add(trk_id)
                    tot_veh[idx] += 1
                    if c_name in cls_mat: cls_mat[c_name][idx] += 1

                boxes[idx].append({"box": [x1/w, y1/h, x2/w, y2/h], "label": c_name.upper(), "id": trk_id})

            a_res = a_model(frame, verbose=False, conf=0.60)[0]
            if len(a_res.boxes) > 0:
                emv_buf[idx] += 1
                boxes[idx].append({"box": a_res.boxes.xyxyn[0].tolist(), "label": "AMBULANCE", "id": "EMV"})
            else:
                emv_buf[idx] = max(0, emv_buf[idx] - 1)
                
            if emv_buf[idx] == K_THRESHOLD: emv_cnts[idx] += 1

            # Update cache right before it potentially pauses on the next cycle
            cached_boxes[idx] = list(boxes[idx])
            cached_dens[idx] = dens[idx]

        # --- 2. PREDICTION (1 Hz Update) ---
        now, elapsed = time.time(), int(time.time() - start_t)
        if elapsed > last_rec:
            if pred:
                dt = datetime.datetime.now()
                p_rho = [max(0.0, min(1.0, float(pred.predict([[dt.weekday(), dt.hour]])[0]) / MAX_HOURLY_VOL))] * 4
            else:
                p_rho = [(ALPHA * min(1.0, dens[i]/C_i)) + ((1-ALPHA) * p_rho[i]) for i in range(4)]
            last_rec = elapsed

        # --- 3. SSM EXECUTION (Deadlock Fix Applied) ---
        t_diff = now - last_sw
        emvs = [i for i, b in enumerate(emv_buf) if b >= K_THRESHOLD]
        g_max = calc_green(dens[act_lane], p_rho[act_lane], act_lane in emvs)
        
        tgt = act_lane
        if emvs:
            tgt = max(emvs, key=lambda i: dens[i])
        else:
            best_lane = dens.index(max(dens))
            
            # 1. Standard Switch: Another lane has strictly MORE traffic
            if dens[best_lane] > dens[act_lane]:
                tgt = best_lane
            # 2. Timeout Switch: Active lane is out of time, or is completely empty (The Wake Up Call)
            elif t_diff >= g_max or (dens[act_lane] == 0 and t_diff >= R_min):
                tgt = (act_lane + 1) % 4 

        # Execute the switch
        if tgt != act_lane and t_diff >= R_min:
            act_lane, last_sw, t_diff = tgt, now, 0.0
            g_max = calc_green(dens[act_lane], p_rho[act_lane], act_lane in emvs)

        print(json.dumps({
            "status": "EMERGENCY" if emvs else "NORMAL",
            "active_lane": act_lane, "timer": int(max(0, g_max - t_diff)),
            "densities": dens, "lane_boxes": boxes
        }), flush=True)
        time.sleep(0.05)

    # --- COMPLETION ---
    print(json.dumps({
        "status": "SIMULATION_COMPLETE", 
        "final_stats": {"total_vehicles": tot_veh, "emergencies": emv_cnts, "class_matrix": cls_mat, "green_times": [int(calc_green(tot_veh[i], p_rho[i], emv_cnts[i] > 0)) for i in range(4)]}
    }), flush=True)

if __name__ == '__main__':
    main()
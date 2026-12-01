import argparse
import json
import math
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

EVENT_COOLDOWN_S = 3.0

COUL_TETE = (0 , 255 , 0)
COUL_VISAGE = (0 , 255 , 0)

COUL_ETAT = {
    "debout": (0, 255, 0),
    "assise": (0, 255, 0),
    "allongee": (0, 255 , 0),
    "cachee": (0, 255 , 0),   # si orange : prioritaire des que le corps est a moitie cache(0,165,255)
}


class LecteurRapide:
    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.numero = 0
        self.actif = True
        self.verrou = threading.Lock()
        threading.Thread(target=self._boucle, daemon=True).start()

    def _boucle(self):
        while self.actif:
            ok, frame = self.cap.read()
            if not ok:
                self.actif = False
                break
            with self.verrou:
                self.frame = frame
                self.numero += 1

    def lire(self):
        with self.verrou:
            return self.frame, self.numero

    def arreter(self):
        self.actif = False


class DetecteurVisage:
    def __init__(self, profil=False):
        base = cv2.data.haarcascades
        self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.profil = None
        if profil:
            self.profil = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        print("Detection de visage : Haar"
              + (" (face + couche + profil)" if profil else " (face + couche)"),
              flush=True)

    def detecter(self, frame):
        """Retourne une liste de ((x1, y1), (x2, y2), score)."""
        visages = []
        h, w = frame.shape[:2]
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Visages droits
        for (x, y, fw, fh) in self.face.detectMultiScale(gris, 1.1, 4, minSize=(30, 30)):
            visages.append(((int(x), int(y)), (int(x + fw), int(y + fh)), 1.0))

        # 2. Visages couches (image tournee de 90 degres dans les deux sens)
        if not visages:
            for rot, code in ((90, cv2.ROTATE_90_CLOCKWISE),
                              (-90, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                g_rot = cv2.rotate(gris, code)
                for (rx, ry, rw, rh) in self.face.detectMultiScale(
                        g_rot, 1.15, 4, minSize=(30, 30)):
                    if rot == 90:
                        x, y, fw, fh = ry, h - (rx + rw), rh, rw
                    else:
                        x, y, fw, fh = w - (ry + rh), rx, rh, rw
                    visages.append(((int(x), int(y)), (int(x + fw), int(y + fh)), 0.75))

        # 3. Visages de profil (gauche et droit, image retournee)
        if self.profil is not None:
            for retourne in (False, True):
                g = cv2.flip(gris, 1) if retourne else gris
                for (x, y, fw, fh) in self.profil.detectMultiScale(
                        g, 1.1, 5, minSize=(40, 40)):
                    if retourne:
                        x = w - (x + fw)
                    visages.append(((int(x), int(y)), (int(x + fw), int(y + fh)), 0.6))
        return visages


def tete_depuis_pose(pts, seuil):
    vis = [(x, y, c) for x, y, c in pts[:5] if c > seuil]
    if len(vis) < 2:
        return None
    xs = [v[0] for v in vis]
    ys = [v[1] for v in vis]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    demi = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.8 + 10
    score = float(sum(v[2] for v in vis) / len(vis))
    return ((int(cx - demi), int(cy - demi)), (int(cx + demi), int(cy + demi)), score)


def centre_dans(boite, p1, p2):
    cx, cy = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    return boite[0][0] <= cx <= boite[1][0] and boite[0][1] <= cy <= boite[1][1]


def analyser_posture(pts, p1, p2, seuil):
    """Retourne (posture, cachee). posture = 'debout' | 'assise' | 'allongee'."""
    w, h = p2[0] - p1[0], p2[1] - p1[1]

    # Sans points cles (modele sans pose) : on deduit selon les proportions de la boite
    if pts is None:
        if w > 1.15 * h:
            return "allongee", False
        if h > 1.7 * w:
            return "debout", False
        return "assise", True

    def vis(i):
        return pts[i][2] > seuil

    def milieu(a, b):
        idx = [i for i in (a, b) if vis(i)]
        if not idx:
            return None
        return np.mean([pts[i][:2] for i in idx], axis=0)

    epaules = milieu(5, 6)
    hanches = milieu(11, 12)
    genoux = milieu(13, 14)
    chevilles = milieu(15, 16)

    nb_vis = sum(1 for i in range(17) if vis(i))
    cachee = nb_vis < 7 or (genoux is None and chevilles is None)

    posture = None
    if epaules is not None and hanches is not None:
        v = hanches - epaules
        longueur = float(np.hypot(v[0], v[1]))
        if longueur > 1:
            angle = math.degrees(math.atan2(abs(v[0]), abs(v[1])))  # 0 = vertical
            if angle > 50:
                posture = "allongee"
            else:
                ref = genoux if genoux is not None else chevilles
                if ref is not None:
                    dy = ref[1] - hanches[1]
                    # Assise : cuisses courtes en Y ou boite presque carree (profil)
                    if dy < 0.7 * longueur or w > 0.75 * h:
                        posture = "assise"
                    else:
                        posture = "debout"
                elif w > 0.8 * h:
                    posture = "assise"

    if posture is None:
        if w > 1.15 * h:
            posture = "allongee"
        elif h > 1.7 * w:
            posture = "debout"
        else:
            posture = "assise"

    return posture, cachee


def libelle_etat(posture, cachee):
    # Pas d'accents : cv2.putText ne les affiche pas
    return f"{posture} (moitie cachee)" if cachee else posture


def couleur_etat(posture, cachee):
    return COUL_ETAT["cachee"] if cachee else COUL_ETAT[posture]


class Detecteur:
    def __init__(self, args):
        import torch

        self.args = args
        self.model = YOLO(args.model)
        self.tete_model = YOLO(args.head_model) if args.head_model else None
        self.visage = None if args.no_face else DetecteurVisage(args.profile)

        gpu = torch.cuda.is_available() and not args.cpu
        nom = args.model.lower()
        if gpu and nom.endswith(".pt"):
            self.kw = dict(device=0, half=True)
        elif gpu and nom.endswith(".engine"):
            self.kw = dict(device=0)
        elif nom.endswith(".pt"):
            self.kw = dict(device="cpu")
        else:
            self.kw = {}
        print(f"Modele : {args.model} | GPU : {'oui' if gpu else 'non'}", flush=True)

        vide = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        self._inferer(vide)
        if self.tete_model:
            self._inferer_tete(vide)

        self.verrou = threading.Lock()
        self.boites = []                      # [(p1, p2, conf, posture, cachee)]
        self.tetes = []                       # [(p1, p2, score, "tete"|"visage")]
        self.confirme = False
        self.ms_total = 0.0
        self.nb_inferences = 0
        self.historique = deque(maxlen=args.window)
        self.actif = True

    def _inferer(self, frame):
        a = self.args
        return self.model(frame, classes=[0], conf=a.conf, iou=a.iou,
                          imgsz=a.imgsz, verbose=False, **self.kw)[0]

    def _inferer_tete(self, frame):
        a = self.args
        return self.tete_model(frame, conf=a.head_conf, iou=a.iou,
                               imgsz=a.imgsz, verbose=False, **self.kw)[0]

    def traiter(self, frame):
        t = time.time()
        res = self._inferer(frame)

        kps = None
        if getattr(res, "keypoints", None) is not None and res.keypoints.data.numel() > 0:
            kps = res.keypoints.data.cpu().numpy()          # (n, 17, 3)

        boites, tetes = [], []
        for i, b in enumerate(res.boxes):
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            p1, p2 = (x1, y1), (x2, y2)
            pts = kps[i] if (kps is not None and i < len(kps)) else None
            posture, cachee = analyser_posture(pts, p1, p2, self.args.kp_conf)
            boites.append((p1, p2, float(b.conf[0]), posture, cachee))
            if pts is not None:
                th = tete_depuis_pose(pts, self.args.kp_conf)
                if th:
                    tetes.append((th[0], th[1], th[2], "tete"))

        if self.tete_model:
            for b in self._inferer_tete(frame).boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                tetes.append(((x1, y1), (x2, y2), float(b.conf[0]), "tete"))

        if self.visage:
            for p1, p2, score in self.visage.detecter(frame):
                if not any(centre_dans((tt[0], tt[1]), p1, p2) for tt in tetes):
                    tetes.append((p1, p2, score, "visage"))
        ms = (time.time() - t) * 1000

        with self.verrou:
            self.boites = boites
            self.tetes = tetes
            self.historique.append(len(boites) > 0 or len(tetes) > 0)
            self.confirme = sum(self.historique) >= self.args.confirm
            self.ms_total += ms
            self.nb_inferences += 1

    def resultat(self):
        with self.verrou:
            return self.boites, self.tetes, self.confirme

    def ms_moyen(self):
        with self.verrou:
            return self.ms_total / self.nb_inferences if self.nb_inferences else 0.0

    def demarrer(self, lecteur):
        threading.Thread(target=self._boucle, args=(lecteur,), daemon=True).start()

    def _boucle(self, lecteur):
        derniere = 0
        while self.actif and lecteur.actif:
            frame, num = lecteur.lire()
            if frame is None or num == derniere:
                time.sleep(0.001)
                continue
            derniere = num
            self.traiter(frame)

    def arreter(self):
        self.actif = False


def ouvrir_camera(source, largeur, hauteur):
    est_webcam = isinstance(source, int)
    if est_webcam and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    if est_webcam:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def dessiner(frame, boites, tetes, confirme, ms):
    for p1, p2, conf, posture, cachee in boites:
        coul = couleur_etat(posture, cachee)
        cv2.rectangle(frame, p1, p2, coul, 2)
        cv2.putText(frame, f"{libelle_etat(posture, cachee)} {conf:.2f}",
                    (p1[0], max(p1[1] - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2)

    for p1, p2, score, nom in tetes:
        coul = COUL_TETE if nom == "tete" else COUL_VISAGE
        cv2.rectangle(frame, p1, p2, coul, 2)
        cv2.putText(frame, f"{nom} {score:.2f}", (p1[0], max(p1[1] - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2)

    if confirme:
        if tetes and not boites:
            label = "TETE / VISAGE DETECTE (corps cache)"
        else:
            etats = ", ".join(libelle_etat(b[3], b[4]) for b in boites)
            label = f"PERSONNE : {etats}"
        color = (0, 160, 0)
    elif boites or tetes:
        label, color = "Detection a confirmer...", (0, 140, 255)
    else:
        label, color = "Aucune personne", (0, 0, 200)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), color, -1)
    cv2.putText(frame, label[:60], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2)
    cv2.putText(frame, f"{ms:.0f} ms", (frame.shape[1] - 90, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="numero de webcam (0, 1...) ou chemin d'une video")
    ap.add_argument("--save", default=None, help="enregistre la video annotee (pas de fenetre)")
    ap.add_argument("--model", default="yolov8s-pose.pt",
                    help="modele YOLO pose (obligatoire pour debout/assise/allongee)")
    ap.add_argument("--head-model", default=None, help="modele YOLO de tetes (optionnel)")
    ap.add_argument("--conf", type=float, default=0.25, help="seuil de confiance corps")
    ap.add_argument("--kp-conf", type=float, default=0.3, help="seuil des points cles")
    ap.add_argument("--head-conf", type=float, default=0.3, help="seuil du modele de tetes")
    ap.add_argument("--iou", type=float, default=0.6, help="seuil NMS")
    ap.add_argument("--imgsz", type=int, default=480, help="taille d'analyse (320 rapide, 640 precis)")
    ap.add_argument("--no-face", action="store_true", help="desactive la detection de visage")
    ap.add_argument("--profile", action="store_true", help="detecte aussi les visages de profil")
    ap.add_argument("--every", type=int, default=1, help="(video) detection une image sur N")
    ap.add_argument("--confirm", type=int, default=2, help="nb de detections positives requises ...")
    ap.add_argument("--window", type=int, default=3, help="... parmi les N dernieres analyses")
    ap.add_argument("--cpu", action="store_true", help="force le CPU")
    ap.add_argument("--width", type=int, default=640, help="largeur de capture webcam")
    ap.add_argument("--height", type=int, default=480, help="hauteur de capture webcam")
    args = ap.parse_args()

    args.confirm = min(args.confirm, args.window)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = ouvrir_camera(source, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {args.source}")

    detecteur = Detecteur(args)
    est_webcam = isinstance(source, int)
    lecteur = LecteurRapide(cap) if est_webcam else None
    if lecteur:
        detecteur.demarrer(lecteur)

    writer = None
    last_event = 0.0
    frames = detections = 0
    derniere_num = 0
    t0 = time.time()

    while True:
        if lecteur:
            frame, num = lecteur.lire()
            if frame is None or num == derniere_num:
                if not lecteur.actif:
                    break
                time.sleep(0.001)
                continue
            derniere_num = num
            frame = frame.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break
            if frames % args.every == 0:
                detecteur.traiter(frame)
        frames += 1

        boites, tetes, confirme = detecteur.resultat()
        dessiner(frame, boites, tetes, confirme, detecteur.ms_moyen())

        if confirme:
            detections += 1
            if time.time() - last_event > EVENT_COOLDOWN_S:
                last_event = time.time()
                evenement = {
                    "kind": "victim",
                    "frame": frames,
                    "body": bool(boites),
                    "head": bool(tetes),
                    "persons": [
                        {"posture": b[3], "half_hidden": bool(b[4])} for b in boites
                    ],
                }
                print("EVENT " + json.dumps(evenement), flush=True)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(frame)
        else:
            cv2.imshow("Detection postures (q = quitter)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    detecteur.arreter()
    if lecteur:
        lecteur.arreter()
    cap.release()
    if writer:
        writer.release()
    if not args.save:
        cv2.destroyAllWindows()
    dt = max(time.time() - t0, 1e-6)
    print(f"Images : {frames} | avec detection confirmee : {detections} | "
          f"affichage : {frames / dt:.1f} images/s | "
          f"analyse moyenne : {detecteur.ms_moyen():.0f} ms")


if __name__ == "__main__":
    main()
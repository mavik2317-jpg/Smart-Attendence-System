
import numpy as np
import cv2 as cv
import face_recognition
import os
from datetime import datetime


train_path = "friends"

images = []
classNames = []
mylist = os.listdir(train_path)
#print(mylist)
for cl in mylist:
    curimg = cv.imread(os.path.join(train_path,cl))
    images.append(curimg)
    classNames.append(os.path.splitext(cl)[0])

#print(classNames)


def findEncodings(images):
    encodelist = []
    for img in images:
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodelist.append(encode)
    return encodelist

encodelist_known = findEncodings(images)
#print(encodelist_known)


cap = cv.VideoCapture(0)
while True:
    success, img = cap.read()
    imgs = cv.resize(img, (0,0), None, 0.75, 0.75)
    imgs = cv.cvtColor(imgs, cv.COLOR_BGR2RGB)

    facesLocList = face_recognition.face_locations(imgs)
    encodeFaceList = face_recognition.face_encodings(imgs, facesLocList)
    
    #name="Unknown"
    for encodeFace, faceLoc in zip(encodeFaceList, facesLocList):           
        matches = face_recognition.compare_faces(encodelist_known, encodeFace)
        faceDist = face_recognition.face_distance(encodelist_known, encodeFace)
        matchIndex = np.argmin(faceDist)          
        #names = []
        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            print(name)
            #print(facesCurFrame)
            (top, right, bottom, left) = faceLoc
            cv.rectangle(imgs, (left, top), (right, bottom), (0, 255, 0), 2)
            cv.putText(imgs, name, (left, top), cv.FONT_HERSHEY_COMPLEX, 0.5, (255,0,0), 1)


    imgs = cv.cvtColor(imgs, cv.COLOR_RGB2BGR)
    imgs = cv.resize(imgs, (0,0), None, 1.5, 1.5)
    cv.imshow("Webcam", imgs)
    if cv.waitKey(1) & 0xFF == ord('x'):
        break



cv.destroyAllWindows()

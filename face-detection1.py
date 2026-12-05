import numpy as np
import cv2 as cv
import face_recognition

img1 = face_recognition.load_image_file("Photos\\train\\Ben Afflek\\2.jpg")
img1 = cv.cvtColor(img1, cv.COLOR_BGR2RGB)
imgTest = face_recognition.load_image_file("Photos\\val\\ben_afflek\\2.jpg")
imgTest = cv.cvtColor(imgTest,cv.COLOR_BGR2RGB)

faceLoc = face_recognition.face_locations(img1)[0]
encodeimg = face_recognition.face_encodings(img1)[0]
cv.rectangle(img1, (faceLoc[3],faceLoc[0]), (faceLoc[1],faceLoc[2]), (255,255,0), 2) 

faceLocTest = face_recognition.face_locations(imgTest)[0]
encodeimgTest = face_recognition.face_encodings(imgTest)[0]
cv.rectangle(imgTest, (faceLocTest[3],faceLocTest[0]), (faceLocTest[1],faceLocTest[2]), (255,255,0), 2)

results = face_recognition.compare_faces([encodeimg], encodeimgTest)
facedes = face_recognition.face_distance([encodeimg], encodeimgTest)
print(results,facedes)
#cv.putText(imgTest, f"{results} {np.round(facedes[0])}", (50,50), cv.FONT_HERSHEY_COMPLEX,1,(255,0,0), 2)

cv.imshow("Ben Afflek", img1)
cv.imshow("Ben Afflek Test", imgTest)
cv.waitKey(0)
cv.destroyAllWindows()
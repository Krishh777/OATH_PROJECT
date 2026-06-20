# importing libraries
# import re
# import sys
# import math
# import boto3
# import copy
# import glob
import cv2 
import numpy as np
from pdf2image import convert_from_path 
import os 
import time
import json
from paddleocr import PaddleOCR
import shutil

def create_folder(output_path, a):
    MAIN_FLODER = f'{output_path}/OATH/{a}'
    OUTPUT_FOLDER= f'{output_path}/OATH/{a}/output'
    PREPROCESS_FOLDER= f'{output_path}/OATH/{a}/preprocess'
    UPLOAD_FOLDER=f'{output_path}/OATH/{a}/upload'

    # creating download folder in local
    if not os.path.exists(MAIN_FLODER):
        os.makedirs(MAIN_FLODER)
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    if not os.path.exists(PREPROCESS_FOLDER):
        os.makedirs(PREPROCESS_FOLDER)

    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)


# function to extract information from image by given region of interest
def roi_value_oath(img, r):
        
    # This code is for paddle paddle ocr
    imgcrop=img[r[0][1]:r[1][1],r[0][0]:r[1][0]]
    ocr = PaddleOCR(use_angle_cls=True, lang='en')

    result = ocr.ocr(imgcrop)
    print(result)

    # draw result
    result = result[0]
    txts = [line[1][0] for line in result]
    value = ""

    if txts:
        print(txts[0])
        value = txts[0]
    
    return value

# function to search a small template in complete image and get those points for data extraction
def search_image(search, complete_image, threshold, roi, text):
    # search image method
    method = cv2.TM_CCOEFF_NORMED
    #print(search)
    # calling small image which need to search in complete image
    small_image = cv2.imread('.\\model\\oath_model\\static'+'\\'+search)
    # getting width and hight of small image
    w, h = small_image.shape[0], small_image.shape[1]
    # searching small image to large image using below function
    res = cv2.matchTemplate(small_image, complete_image, method)
    loc = np.where( res >= threshold)
    # getting all points which matches with small image
    pt_lst=[]
    value_lst=[]
    value=''
    for pt in zip(*loc[::-1]):
        if len(pt)>1:
            pt_lst.append(pt)

    for t, pt in enumerate(pt_lst):
        #print(pt)
        ch=False
        if t==0:
            ch=True
        else:
            if (pt_lst[t-1][1]+100)<pt[1]:
                ch=True
        if ch:
            x1=pt[0]+roi[0]
            y1=pt[1]+roi[1]
            x2=pt[0]+h+roi[2]
            y2=pt[1]+w+roi[3]
            r=[(x1,y1),(x2,y2)]
            #print(r)
            if text=='text':
                value=roi_value_oath(complete_image, r)
                value_lst.append(value)
            else:
                pass
                # value=check_box_value(complete_image, r)
                # return value
    if value_lst:
        return value_lst
    else:
        return value
# function to check list of images one by one in complete image if found then stop and get that value only
def sign_func(small, complete_image, threshold, roi):
    for z in small:
        value=search_image(z, complete_image, threshold, roi, 'text')
        if value:
            value=value[0]
            break
    return value

start=time.time()

def run_oath_fun(oath_all_lst, doc_code_folders, output_path):
    
    INPUT_FOLDER=doc_code_folders

    for a in oath_all_lst:
        image_counter = 0
        file={}

        if (a.endswith('.pdf') or a.endswith('.PDF')) and ('_OATH' in a or '_oath' in a):

            create_folder(output_path, a)

            # complete path for file which need to process
            path_file = os.path.join(INPUT_FOLDER, a)
            print(path_file)
            page = convert_from_path(path_file,dpi=220,poppler_path=r'.\poppler-0.68.0\bin')

            PREPROCESS_FOLDER= f'{output_path}/OATH/{a}/preprocess'
            page_dict={}
            
            for page_itr in page:
                filename = PREPROCESS_FOLDER+'\\'+"page_"+str(image_counter)+".jpg"
                page_itr.save(filename, 'JPEG')
                image_counter+=1
                page_dict[f'{image_counter}']=filename

            print("This is image count value : ", image_counter)

            counter=1
            file['page_dict']=page_dict
            
            for file_a in os.listdir(PREPROCESS_FOLDER):
                print(file)
                if file_a.endswith('.jpg'):
                    # reading image using opencv
                    filename = os.path.join(PREPROCESS_FOLDER,file_a)
                    img=cv2.imread(filename)
                    
                    # list of images which need to be searched
                    legal_lst=['legal.jpg','legal1.jpg','legal2.jpg','legal3.jpg','legal4.jpg','legal5.jpg','legal6.jpg','legal7.jpg',
                    'legal8.jpg','legal9.jpg','legal10.jpg','legal11.jpg','legal12.jpg','legal13.jpg','legal14.jpg','legal15.jpg',
                    'legal16.jpg','legal17.jpg','legal18.jpg','legal19.jpg','legal20.jpg','legal21.jpg','legal22.jpg','legal23.jpg',
                    'legal24.jpg','legal25.jpg','legal26.jpg','legal27.jpg','legal28.jpg','legal29.jpg','legal30.jpg','legal31.jpg',
                    'legal32.jpg','legal33.jpg','legal34.jpg','legal35.jpg','legal36.jpg','legal37.jpg','legal38.jpg','legal39.jpg',
                    'legal40.jpg','legal41.jpg','legal42.jpg','legal43.jpg','legal44.jpg','legal45.jpg', 'legal46.jpg', 'legal47.jpg', 
                    'legal48.jpg', 'legal49.jpg', 'legal50.jpg', 'legal51.jpg', 'legal52.jpg', 'legal53.jpg', 'legal54.jpg', 'legal55.jpg', 
                    'legal56.jpg', 'legal57.jpg', 'legal58.jpg', 'legal59.jpg', 'legal60.jpg', 'legal61.jpg', 'legal62.jpg', 'legal63.jpg', 
                    'legal64.jpg', 'legal65.jpg', 'legal66.jpg', 'legal67.jpg', 'legal68.jpg', 'legal69.jpg', 'legal70.jpg', 'legal71.jpg', 
                    'legal72.jpg', 'legal73.jpg', 'legal74.jpg', 'legal75.jpg', 'legal76.jpg', 'legal77.jpg', 'legal78.jpg', 'legal79.jpg', 
                    'legal80.jpg', 'legal81.jpg', 'legal82.jpg', 'legal83.jpg', 'legal84.jpg', 'legal85.jpg', 'legal86.jpg', 'legal87.jpg', 
                    'legal88.jpg', 'legal89.jpg', 'legal90.jpg', 'legal91.jpg', 'legal92.jpg', 'legal93.jpg', 'legal94.jpg', 'legal95.jpg', 
                    'legal96.jpg', 'legal97.jpg', 'legal98.jpg', 'legal99.jpg', 'legal100.jpg', 'legal101.jpg', 'legal102.jpg', 'legal103.jpg', 
                    'legal104.jpg', 'legal105.jpg', 'legal106.jpg', 'legal107.jpg', 'legal108.jpg', 'legal109.jpg', 'legal110.jpg', 'legal111.jpg', 
                    'legal112.jpg', 'legal113.jpg', 'legal114.jpg', 'legal115.jpg', 'legal116.jpg', 'legal117.jpg', 'legal118.jpg', 'legal119.jpg', 
                    'legal120.jpg', 'legal121.jpg', 'legal122.jpg', 'legal123.jpg', 'legal124.jpg', 'legal125.jpg', 'legal126.jpg', 'legal127.jpg', 
                    'legal128.jpg', 'legal129.jpg', 'legal130.jpg', 'legal131.jpg', 'legal132.jpg', 'legal133.jpg', 'legal134.jpg', 'legal135.jpg', 
                    'legal136.jpg', 'legal137.jpg', 'legal138.jpg', 'legal139.jpg', 'legal140.jpg', 'legal141.jpg', 'legal142.jpg', 'legal143.jpg', 
                    'legal144.jpg', 'legal145.jpg', 'legal146.jpg', 'legal147.jpg', 'legal148.jpg', 'legal149.jpg', 'legal150.jpg', 'legal151.jpg', 
                    'legal152.jpg', 'legal153.jpg', 'legal154.jpg', 'legal155.jpg', 'legal156.jpg', 'legal157.jpg', 'legal158.jpg', 'legal159.jpg', 
                    'legal160.jpg', 'legal161.jpg', 'legal162.jpg', 'legal163.jpg', 'legal164.jpg', 'legal165.jpg', 'legal166.jpg', 'legal167.jpg', 
                    'legal168.jpg', 'legal169.jpg', 'legal170.jpg', 'legal171.jpg', 'legal172.jpg', 'legal173.jpg', 'legal174.jpg', 'legal175.jpg', 
                    'legal176.jpg', 'legal177.jpg', 'legal178.jpg', 'legal179.jpg', 'legal180.jpg', 'legal181.jpg', 'legal182.jpg', 'legal183.jpg', 
                    'legal184.jpg', 'legal185.jpg', 'legal186.jpg', 'legal187.jpg', 'legal188.jpg', 'legal189.jpg', 'legal190.jpg', 'legal191.jpg', 
                    'legal192.jpg', 'legal193.jpg', 'legal194.jpg', 'legal195.jpg', 'legal196.jpg', 'legal197.jpg', 'legal198.jpg', 'legal199.jpg', 
                    'legal200.jpg', 'legal201.jpg', 'legal202.jpg', 'legal203.jpg', 'legal204.jpg', 'legal205.jpg', 'legal206.jpg', 'legal207.jpg', 
                    'legal208.jpg', 'legal209.jpg', 'legal210.jpg', 'legal211.jpg', 'legal212.jpg', 'legal213.jpg','legal214.jpg',
                    'legal215.jpg','legal216.jpg','legal217.jpg','legal218.jpg','legal219.jpg','legal220.jpg']
                    roi=[124, 51, 380, 81]
                    value=sign_func(legal_lst, img, 0.6, roi) # getting value whichever found earlier from list
                    if value:
                        file[f'inventor_{counter}']=value
                        counter+=1
                    else:
                        # getting 2 inventor name from this below list
                        legal_lst_inv=['legal_inv.jpg']
                        roi=[-45, 80, 300, 100]
                        value=sign_func(legal_lst_inv, img, 0.6, roi)
                        if value:
                            file['inventor_'+str(counter)]=value
                            counter+=1
                        germen=['german_first_inventor.jpg','german_second_inventor.jpg']
                        roi_lst=[[4, 55, 363, 118],[0, 73, 17, 120]]
                        value=''
                        for e, i in enumerate(germen):
                            roi=roi_lst[e]
                            value=search_image(i, img, 0.6, roi, 'text')

                        # if still template not found then checking below template and as it can found multiple times so keep adding all inventor name information
                        if not value:
                            value=''
                            full_name=['full_name.jpg']
                            roi_lst=[[18, 63, 1182, 55]]
                            for e, i in enumerate(full_name):
                                roi=roi_lst[e]
                                value=search_image(i, img, 0.6, roi, 'text')
                                if value:
                                    for j in value:
                                        file['inventor_'+str(counter)]=j
                                        counter+=1
                        # if any of above not found in image then checking from below given template image
                        if not value:
                            auth_name=['no_auth.jpg','no_auth_legal.jpg','no_auth1.jpg']
                            roi_lst=[[517, 193, -227, 167], [0, 220, 0, 220], [-383, 823, -340, 840]]
                            for e, i in enumerate(auth_name):
                                roi=roi_lst[e]
                                value=search_image(i, img, 0.6, roi, 'text')
                                if value:
                                    file['inventor_'+str(counter)]=value[0]
                                    break
                        
                        if not value:
                            lnoi=['lnoi_legal_1.jpg','lnoi_legal_2.jpg','lnoi_legal_3.jpg']
                            roi_lst=[[385, -30, 600, 30]]
                            value=''
                            for e, i in enumerate(lnoi):
                                roi=roi_lst[0]
                                value = search_image(i,img,0.7,roi,'text')
                                print("This is the value : ",value)
                                if value:
                                    file['inventor_'+str(counter)]=value[0]
                                    counter+=1
                                    break                            
                        
                        if not value:
                            lnoi1=['name_lst_fst_1.jpg','name_lst_fst_2.jpg','name_lst_fst_3.jpg']
                            roi_lst=[[400, -5, 800, 10]]
                            value=''
                            for e, i in enumerate(lnoi1):
                                roi=roi_lst[0]
                                value = search_image(i,img,0.6,roi,'text')
                                # print("This is the value : ",value)
                                if value:
                                    for j in value:
                                        file['inventor_'+str(counter)]=j
                                        counter+=1
                                    break

                        if not value:
                            lnoi1=['inventor_sign.jpg']
                            roi_lst=[[10,40,150,70]]
                            value=''
                            for e, i in enumerate(lnoi1):
                                roi=roi_lst[0]
                                value = search_image(i,img,0.6,roi,'text')
                                # print("This is the value : ",value)
                                if value:
                                    for j in value:
                                        file['inventor_'+str(counter)]=j
                                        counter+=1
                                    break
                    


        print("This is result : ",file)

        # creating json file name
        filen=a.replace('pdf','json')

        OUTPUT_FOLDER= f'{output_path}/OATH/{a}/output'
        # create an json file and write data to it.
        with open(os.path.join(OUTPUT_FOLDER) + "\\" + filen, 'w') as outfile:
            json.dump(file, outfile)

            end=time.time()
            tot=end-start
            print('Total time taken {} seconds'.format(tot))

        time.sleep(1)

        if (a.endswith('.pdf') or a.endswith('.PDF'))  and ('_OATH' in a or '_oath' in a):
            print(a)
            path_file = os.path.join(INPUT_FOLDER, a)
            UPLOAD_FOLDER=f'{output_path}/OATH/{a}/upload'
            shutil.move(path_file, UPLOAD_FOLDER)


        # check1_path = glob.glob('./preprocess/*')
        # for f in check1_path:
        #     os.remove(f)
from oath_run import run_oath_fun

files = ["21069_16192469_2021-10-20_OATH.pdf"]  # exact PDF name

input_folder = r"C:\Users\Krish\Desktop\onedriveDesktop\PROJECTS\INTERNSHIP_PROJECTS\OATH_PROJECT\input_pdfs"
output_folder = r"C:\Users\Krish\Desktop\onedriveDesktop\PROJECTS\INTERNSHIP_PROJECTS\OATH_PROJECT\output"

run_oath_fun(files, input_folder, output_folder)
    
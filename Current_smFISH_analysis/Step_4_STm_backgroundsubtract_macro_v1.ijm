// this allows you to loop through folders and make a merge of all channels

// first tell it where image position folders are located
input = "/Volumes/salmonella/users/gloria/20250724_smFISH_iNOS_LPSOnly/smFISH_Data/24hr/STm_Images_Raw/";
// use a print statement to check that you did this correctly
print("Input:", input);
// this should get a list of all the subfolders in the parent folder
list = getFileList(input);

print("List Length:", list.length);

//for (i = 0; i < 1; i++) {            //activate this line to test if macro is working. comment out line 21.

for (i = 0; i < list.length; i++) {    //comment out this line when testing if macro is working
	print("List:", list[i]);
	list[i] = replace( list[i], "/", "" );
	print("Edited List:", list[i]);
	image_path = input + list[i];
	print("Image Path:", image_path);
	open(image_path);
	run("Subtract Background...", "rolling=3");
	sub = substring(list[i], 0, 20); 
	rename(sub);
	file_to_save = sub + "_background_subtracted.tiff";
	path_to_save = "/Volumes/salmonella/users/gloria/20250724_smFISH_iNOS_LPSOnly/smFISH_Data/24hr/STm_Images_Background_Sub/" + file_to_save; 
	saveAs(path_to_save);
	run("Close All");
 
}
   

	// for each folder open the images for each channel
	// merge them using different colors
	// rename the composite to be the folder name
	// close the original images



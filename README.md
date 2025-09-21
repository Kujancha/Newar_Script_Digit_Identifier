# An attempt to use a self-made Ariticial Neural Netork to identify digits written in the Newar Script
The Newar script, also known as the Pracalit Nepal Script belongs to a family of scripts called the Nepalese scripts which all derived from the Brahmi Script and was used extensively throughout 
Nepalese history o write Sanskrit and Nepal Bhasa (today known as the Newar Language) from at least the 10th century until 1769 , when it was replaced by the more common Devanagari script after the rise of the Shah
Dynasty which saw the rise of the language today known as Nepali. However, the scriptis still used by speakers of the Newar Language.

In this project, I have attempted to train a artificial neural network to recognize the digits of the Newar script, and the training data was sourced from historical books and documents written between the 16th
and the 18th century.

The Articial Neural Netowrk was created using the numpy library only, utlizing a sigmoid activation function and the classic backpropagation algorithm paired with stochastic gradient descent.

The Digit Recognizer is considered the <it>hello world</it> of the Deep Learning World and with this project I have attempted something new by training it to recognize digits in a historically important script
of Nepal.
<hr>
# Issues
Despite using multiple layers with many neurons, the project still has a poor result. Perhaps, more advaced models of neural netowrks, including a convolutional neural network might help (and this attempt will be
done soon), as for now, a bulk of this error can be explained due to the fact that the training data is not a high quality dataset as provided by MNSIT, but rather screenshots of digits from handwritten books
and documents from the 16th to 18th century.

 Following is a sample images from the dataset
<ul>
   :<img width="157" height="188" alt="seven4" src="https://github.com/user-attachments/assets/361a1bfb-ddd0-4911-80d1-4f125d9a8c79" />
  <li>
    This represents the digit 7. 
  </li>
  <img width="235" height="288" alt="nine4" src="https://github.com/user-attachments/assets/a79b80ff-3353-4b2d-81fa-ebb5286cfc77" />
  <li>
    This represnets the digit 9.
  </li>
</ul>
<hr>
Because the dataset was manually collected, there obviously is not much variety nor the sheer size that MNSIT offers.The opencv library was used then to manipulate the image to make it model ready. 
To somewhat getaround this problem, the opencv library was used to augment the sample by rotating and translating the image by random amounts to create a sample size of 1470, which still is dwarfed by the 
MNSIT sample size. 
(on my defence, i previously had a lot more screenshot but i accidently deleted them lol and taking all those screenshots again is such a bore)

<hr>
**Following is what the sample looks like after augmentation**
<img width="64" height="64" alt="five2_aug9" src="https://github.com/user-attachments/assets/034034f5-73f2-4725-8ed2-8c81d7e7bb37" />
<img width="64" height="64" alt="five2_aug8" src="https://github.com/user-attachments/assets/92298503-d36f-478a-a69a-58c8ae246f11" />
<br>
Above are two digits representing the number 5, a subset of the augmentation produced from the following original image:
<img width="144" height="152" alt="five2" src="https://github.com/user-attachments/assets/8c9484ae-1dd0-4be0-82c4-ca86243ddb53" />
<br>

<hr>
To run the code you need the following libraries:
<ul>
 <li>numpy</li>
 <li>opencv</li>
 <li>tensorflow (if you want to play with the augment. Is not included in requirements.txt)</li>
</ul>
Simply run pip install -r requirements.txt on the terminal, which should install all requirements.
Additionally, Jupyter Notebook can also be used to run the .ipynb file, else VSCode works fine too.

